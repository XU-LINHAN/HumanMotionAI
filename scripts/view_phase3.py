"""Play all four groups in Viser on a shared video clock."""

import argparse
from pathlib import Path
from threading import RLock
from time import monotonic, sleep

import mediapipe as mp
import numpy as np
import viser

EDGES = np.array(sorted(mp.solutions.pose.POSE_CONNECTIONS))
COLORS = ((100, 114, 132), (218, 133, 41), (33, 150, 170), (53, 86, 188))


class PlaybackClock:
    def __init__(self, timestamps):
        self.timestamps = timestamps
        self.position = 0.
        self.anchor = 0.
        self.speed = 1.
        self.playing = False

    def advance(self, now):
        if self.playing:
            self.position = min(self.position + (now - self.anchor) * self.speed, self.timestamps[-1])
            self.anchor = now
            if self.position >= self.timestamps[-1]:
                self.playing = False
        return int(np.searchsorted(self.timestamps, self.position, side="right") - 1)

    def seek(self, index):
        index = int(np.clip(index, 0, len(self.timestamps) - 1))
        self.position = float(self.timestamps[index])
        self.playing = False
        return index

    def toggle(self, now):
        if self.playing:
            self.advance(now)
            self.playing = False
        else:
            if self.position >= self.timestamps[-1]:
                self.seek(0)
            self.anchor = now
            self.playing = True


def load_comparison(path):
    groups = {}
    reference = None
    for group in "ABCD":
        with np.load(path / f"{group}.npz", allow_pickle=False) as file:
            data = {key: file[key] for key in (
                "timestamps_s", "shot_boundary_mask", "frame_indices", "xyz", "valid_mask", "video_id")}
        time = data["timestamps_s"]
        n = len(time)
        if (n == 0 or not np.isfinite(time).all() or time[0] != 0
                or not (np.diff(time) > 0).all() or data["xyz"].shape != (n, 33, 3)
                or data["shot_boundary_mask"].shape != (n,)
                or not np.array_equal(data["frame_indices"], np.arange(n))
                or not np.array_equal(data["valid_mask"], np.isfinite(data["xyz"]).all(axis=2))):
            raise ValueError(f"Group {group} has invalid geometry, timestamps or frame indices")
        if reference is not None and any(
            not np.array_equal(data[key], reference[key])
            for key in ("timestamps_s", "shot_boundary_mask", "video_id")
        ):
            raise ValueError(f"Group {group} is out of sync")
        reference = data
        groups[group] = data
    return groups


def scene_at(groups, index):
    for data in groups.values():
        xyz = data["xyz"][index]
        valid = data["valid_mask"][index]
        edges = EDGES[valid[EDGES].all(axis=1)]
        yield xyz[valid], xyz[edges]


def setup_viewer(server, groups):
    reference = groups["A"]
    timestamps = reference["timestamps_s"]
    clock = PlaybackClock(timestamps)
    lock = RLock()
    server.scene.set_up_direction("+y")

    @server.on_client_connect
    def on_client(client):
        client.camera.position = (0., 1.65, 5.7)
        client.camera.look_at = (0., 0.42, 0.)
    markers = []
    for i, (group, color) in enumerate(zip(groups, COLORS)):
        offset = ((i - 1.5) * 1.8, 0., 0.)
        server.scene.add_label(f"/{group}/title", f"Group {group}",
                               position=(offset[0], 2.25, 0.))
        dots = server.scene.add_point_cloud(f"/{group}/joints", np.zeros((1, 3)), color,
                                            point_size=.026, position=offset)
        edges = server.scene.add_line_segments(f"/{group}/bones", np.zeros((1, 2, 3)), color,
                                               line_width=2., position=offset)
        markers.append((dots, edges, np.asarray(color, dtype=np.uint8)))
    status = server.gui.add_markdown("")
    frame = server.gui.add_slider("Original frame", 0, max(1, len(timestamps) - 1), 1, 0,
                                  disabled=len(timestamps) == 1)
    speed = server.gui.add_slider("Speed", .25, 2., .25, 1.)
    play = server.gui.add_button("Play / pause")
    back = server.gui.add_button("Previous frame")
    forward = server.gui.add_button("Next frame")
    last_index = None

    def show(index):
        nonlocal last_index
        if index == last_index:
            return
        with server.atomic():
            for (dots, edges, color), (point_cloud, lines) in zip(markers, scene_at(groups, index)):
                dots.visible, edges.visible = len(point_cloud) > 0, len(lines) > 0
                if len(point_cloud):
                    dots.points = point_cloud
                    dots.colors = np.tile(color, (len(point_cloud), 1))
                if len(lines):
                    edges.points = lines
                    edges.colors = np.tile(color, (len(lines), 2, 1))
            frame.value = index
            cut = " · shot start" if reference["shot_boundary_mask"][index] else ""
            counts = " · ".join(f"{group}: {data['valid_mask'][index].sum()}/33"
                                for group, data in groups.items())
            status.content = f"**{reference['video_id']} · {timestamps[index]:.3f} s{cut}**\n\n{counts}"
        last_index = index

    @frame.on_update
    def on_seek(event):
        if event.client is not None:
            requested = int(event.target.value)
            with lock:
                show(clock.seek(requested))

    @speed.on_update
    def on_speed(event):
        with lock:
            clock.advance(monotonic())
            clock.speed = float(event.target.value)

    @play.on_click
    def on_play(_):
        with lock:
            clock.toggle(monotonic())

    @back.on_click
    def on_back(_):
        with lock:
            show(clock.seek(clock.advance(monotonic()) - 1))

    @forward.on_click
    def on_forward(_):
        with lock:
            show(clock.seek(clock.advance(monotonic()) + 1))

    def tick(now):
        with lock:
            show(clock.advance(now))

    show(0)
    return clock, tick


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path, help="Directory containing A.npz through D.npz")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    groups = load_comparison(args.clip)
    server = viser.ViserServer(host="127.0.0.1", port=args.port)
    try:
        _, tick = setup_viewer(server, groups)
        print(f"Open http://127.0.0.1:{server.get_port()}", flush=True)
        while True:
            tick(monotonic())
            sleep(1 / 60)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()

from dataclasses import dataclass
from math import dist

from .image_processing import Detection


@dataclass
class Track:
    center: tuple[int, int]
    side: int
    lost: int = 0


class FishTracker:
    def __init__(self, line_x: int, max_distance: float = 50, max_lost: int = 10):
        self.line_x = line_x
        self.max_distance = max_distance
        self.max_lost = max_lost
        self.tracks: dict[int, Track] = {}
        self.counted: set[int] = set()
        self.next_id = 1

    def side(self, x: int) -> int:
        if x < self.line_x - 3:
            return -1
        if x > self.line_x + 3:
            return 1
        return 0

    def update(self, detections: list[Detection]) -> list[tuple[int, Detection]]:
        candidates = []
        for identifier, track in self.tracks.items():
            for index, detection in enumerate(detections):
                distance = dist(track.center, detection.center)
                if distance <= self.max_distance:
                    candidates.append((distance, identifier, index))

        assigned_ids = set()
        assigned_detections = set()
        result = []
        for _, identifier, index in sorted(candidates):
            if identifier in assigned_ids or index in assigned_detections:
                continue
            track = self.tracks[identifier]
            detection = detections[index]
            side = self.side(detection.center[0])
            # Giữ phía trước đó khi tâm nằm trong vùng đệm của vạch.
            if side and track.side and side != track.side:
                self.counted.add(identifier)
            track.center = detection.center
            track.side = side or track.side
            track.lost = 0
            assigned_ids.add(identifier)
            assigned_detections.add(index)
            result.append((identifier, detection))

        for identifier in self.tracks.keys() - assigned_ids:
            track = self.tracks[identifier]
            track.lost += 1
            if track.lost > self.max_lost:
                del self.tracks[identifier]

        for index, detection in enumerate(detections):
            if index in assigned_detections:
                continue
            identifier = self.next_id
            self.next_id += 1
            self.tracks[identifier] = Track(detection.center, self.side(detection.center[0]))
            result.append((identifier, detection))
        return result

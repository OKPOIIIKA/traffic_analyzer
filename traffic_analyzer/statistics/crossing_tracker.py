import numpy as np
from typing import Dict, Tuple, Any, List
from datetime import datetime

class CrossingTrackerTest:
    """
    Статистика пересечений зон (полигоны) и линий для треков.

    При инициализации принимает:
      - zones: Dict[name, List[(x,y),...]]
      - lines: Dict[name, ((x1,y1),(x2,y2)), ...]
      - csv_writer: CSVWriter instance
    """

    def __init__(
        self,
        zones: Dict[str, List[Tuple[int,int]]],
        lines: Dict[str, Tuple[Tuple[int,int], Tuple[int,int]]],
        csv_writer,
    ):
        self.zones = zones or {}
        self.lines = lines or {}
        self.csv_writer = csv_writer
        # для каждого track_id храним последний знак стороны для каждой линии
        self._line_side: Dict[int, Dict[str, int]] = {}
        # для каждого track_id храним последнюю зону
        self._zone_last: Dict[int, str] = {}

    def update(
        self,
        track_id: int,
        cx: int,
        cy: int,
        info: Dict[str, Any],
        frame_idx: int
    ) -> None:
        """
        Вызывается каждый кадр для каждого трека,
        обновляет info["start_zone"/"end_zone"] и info["start_line"/"end_line"].
        Если пересечены 2 разные линии или 2 разные зоны, записывает в CSV.
        """

        now_iso = datetime.now().isoformat()

        # 1) зоны
        if self.zones:
            # Определяем текущую зону по центру бокса (cx, cy)
            zone = self._get_zone_for_point(cx, cy)

            # Получаем предыдущую зону для этого трека
            prev_zone = self._zone_last.get(track_id, None)

            # Если это первая зона для трека
            if info["start_zone"] is None and zone is not None:
                info["start_zone"] = zone
                info["enter_time"] = now_iso # Время входа в первую зону

            # Если трек уже был в зоне и теперь в другой
            if prev_zone is not None and zone is not None and prev_zone != zone:
                # Это переход из одной зоны в другую
                info["end_zone"] = zone
                info["exit_time"] = now_iso # Время входа в новую (и последнюю) зону

                # *** НОВОЕ: проверяем, пересёк ли трек 2 разные зоны ***
                if info["start_zone"] is not None and info["end_zone"] is not None and info["start_zone"] != info["end_zone"]:
                    self._write_crossing_to_csv(info, now_iso)

            # Обновляем последнюю зону для следующего кадра
            self._zone_last[track_id] = zone

        # 2) линии
        if self.lines:
            if track_id not in self._line_side:
                self._line_side[track_id] = {}

            # Проверяем пересечение для каждой линии
            for name, (p1, p2) in self.lines.items():
                # Определяем, в какой стороне от линии находится центр бокса (cx, cy)
                cur_side = self._side_of_line(cx, cy, p1, p2)

                # Получаем предыдущую сторону для этой линии
                prev_side = self._line_side[track_id].get(name, cur_side)

                # Обновляем сторону в словаре
                self._line_side[track_id][name] = cur_side

                # Проверяем, пересекает ли объект линию
                if self._crossed(prev_side, cur_side) and self._point_between_segment(cx, cy, p1, p2):
                    # Если это первая зафиксированная линия для трека
                    if info["start_line"] is None:
                        info["start_line"] = name
                        # Если enter_time ещё не установлен (например, через зону), ставим его
                        if info["enter_time"] is None:
                            info["enter_time"] = now_iso
                    # Обновляем последнюю пересечённую линию
                    info["end_line"] = name
                    # Время выхода (пересечения последней линии)
                    info["exit_time"] = now_iso

                    # *** НОВОЕ: проверяем, пересёк ли трек 2 разные линии ***
                    if info["start_line"] is not None and info["end_line"] is not None and info["start_line"] != info["end_line"]:
                        self._write_crossing_to_csv(info, now_iso)

    def _write_crossing_to_csv(self, info: Dict[str, Any], cross_time: str):
        """
        Записывает информацию о пересечении в CSV.
        """
        # Формируем строку в том же порядке, что и CSV_HEADER в CSVWriter
        row = [
            info["track_id"],
            info["class_id"],         # <-- должен быть заполнен к этому моменту
            info["axles"],            # <-- должен быть заполнен к этому моменту
            info["start_zone"],
            info["end_zone"],
            info["start_line"],
            info["end_line"],
            info["first_frame"],
            info["last_frame"],
            info["length_frames"],
            info["enter_time"],
            info["exit_time"],
        ]
        self.csv_writer.write_row(row)
        print(f"[CSV] Track {info['track_id']} ({info['class_id']}) crossed lines/zones at frame {info['last_frame']}")

    # --- Вспомогательные "старые" геометрические функции: ---
    def _point_in_poly(self, x: int, y: int, poly: List[Tuple[int,int]]) -> bool:
        inside = False
        n = len(poly)
        px, py = x, y
        x1, y1 = poly[0]
        for i in range(1, n + 1):
            x2, y2 = poly[i % n]
            if min(y1, y2) < py <= max(y1, y2) and px <= max(x1, x2):
                if y1 != y2:
                    xinters = (py - y1) * (x2 - x1) / (y2 - y1 + 1e-9) + x1
                if x1 == x2 or px <= xinters:
                    inside = not inside
            x1, y1 = x2, y2
        return inside

    def _get_zone_for_point(self, x: int, y: int) -> Any:
        for name, poly in self.zones.items():
            if self._point_in_poly(x, y, poly):
                return name
        return None

    def _side_of_line(
        self,
        px: int, py: int,
        p1: Tuple[int,int],
        p2: Tuple[int,int]
    ) -> int:
        return int(np.sign(
            (px - p1[0])*(p2[1] - p1[1]) - (py - p1[1])*(p2[0] - p1[0])
        ))

    def _point_between_segment(
        self,
        px: int, py: int,
        p1: Tuple[int,int],
        p2: Tuple[int,int],
        margin: int = 5
    ) -> bool:
        xmin, xmax = sorted([p1[0], p2[0]])
        ymin, ymax = sorted([p1[1], p2[1]])
        return (xmin - margin <= px <= xmax + margin) and (ymin - margin <= py <= ymax + margin)

    def _crossed(self, prev: int, cur: int) -> bool:
        return prev != 0 and cur != 0 and prev != cur
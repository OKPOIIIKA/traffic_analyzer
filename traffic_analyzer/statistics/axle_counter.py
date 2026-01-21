import numpy as np
from sklearn.linear_model import RANSACRegressor
from typing import Tuple, List, Dict, Any, Optional

from detectors.detector import Detector
from utils.image_utils import crop_image    

class AxleCounter:
    """
    Считает оси «стабильно» и отдаёт всё, что нужно для отрисовки.
    """

    def __init__(self, cfg: Dict[str, Any]):
        self.wheel_detector   = Detector(cfg['wheels_detector'])
        self.ransac_residual  = cfg.get('ransac_residual_threshold', 5)
        self.ransac_max_trials= cfg.get('ransac_max_trials', 100)

        self._max_values  = {}  # track_id -> int (максимальное количество осей)

    def _fit_ransac(self, centers: np.ndarray) -> Tuple[np.ndarray, Optional[RANSACRegressor]]:
        n = len(centers)
        if n < 2:
            return np.zeros(n, dtype=bool), None
        X = centers[:,0].reshape(-1,1)
        y = centers[:,1]
        try:
            r = RANSACRegressor(
                residual_threshold=self.ransac_residual,
                max_trials=self.ransac_max_trials,
                min_samples=2,
                random_state=42
            )
            r.fit(X, y)
            return r.inlier_mask_, r
        except ValueError:
            return np.ones(n, dtype=bool), None

    def process(
        self,
        frame: np.ndarray,
        bbox: Tuple[int,int,int,int],
        track_id: int,
        frame_idx: int,
        padding: int = 0
    ) -> Tuple[
          int,                        # final axle count (максимальное значение)
          List[Dict[str,Any]],        # wheel detections
          np.ndarray,                 # centers
          np.ndarray,                 # inlier mask
          Optional[RANSACRegressor],  # model
          int, int                    # ox, oy
    ]:
        x1, y1, x2, y2 = bbox
        crop, ox, oy = crop_image(frame, x1, y1, x2, y2, padding)
        if crop is None or crop.size == 0:
            # Возвращаем последнее максимальное значение, если кроп пуст
            # Если трек новый и кроп пуст, возвращаем default_axles
            last_max = self._max_values.get(track_id, 2) # Используем 2 как fallback
            return (
                last_max, [], 
                np.zeros((0,2)), np.zeros(0, dtype=bool),
                None, ox, oy
            )

        # 1) detect wheels
        wheel_dets = self.wheel_detector.detect(crop)

        # 2) compute centers
        centers = np.array([
            [(b[0]+b[2]) / 2, (b[1]+b[3]) / 2]
            for d in wheel_dets for b in [d['bbox']]
        ])

        # 3) RANSAC
        if len(centers) >= 2:
            mask, model = self._fit_ransac(centers)
            raw_axes = int(mask.sum())
        else:
            mask, model = np.zeros(len(centers), bool), None
            raw_axes = 2 # Если RANSAC не применим, считаем как минимум 2 оси

        # 4) обновление максимального значения
        current_max = self._max_values.get(track_id, 2) # Начинаем с 2, если трек новый
        new_max = max(current_max, raw_axes)
        self._max_values[track_id] = new_max

        return (
            self._max_values[track_id], # Возвращаем максимальное значение
            wheel_dets,
            centers,
            mask,
            model,
            ox, oy
        )
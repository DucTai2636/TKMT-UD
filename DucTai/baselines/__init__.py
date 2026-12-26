"""Các baseline rẻ cho N3: Persistence, Seasonal Naive, SARIMAX.

Mọi baseline có cùng giao diện:

    predict(train: DataFrame, test: DataFrame) -> DataFrame
        cột: date, y_true, y_hat, lo90, hi90

``train`` và ``test`` là 2 phần của cùng một fold rolling-origin (xem
``data.make_folds``). Mọi thứ cần ước lượng (phân vị phần dư, hệ số mô hình)
chỉ được tính trên ``train``.
"""

from .naive import persistence, seasonal_naive
from .sarimax import sarimax

MODELS = {
    "persistence": persistence,
    "seasonal_naive": seasonal_naive,
    "sarimax": sarimax,
}

# Face Detection on WIDER FACE Subset

## Цель

Проект выполнен в рамках тестового задания Junior Computer Vision Engineer.
Основная цель — продемонстрировать умение:

* работать со стандартными библиотеками CV (OpenCV, Pandas, NumPy);
* строить пайплайн детекции лиц;
* оценивать качество работы моделей метриками precision, recall, accuracy;
* измерять скорость выполнения;
* аргументировать выбор методов.

## Задача

Использовать небольшую часть датасета WIDER FACE и построить пайплайн детекции лиц.

Реализовано:

* два детектора: Haar Cascade и DNN (ResNet-SSD, OpenCV Caffe model);
* применение моделей ко всем изображениям датасета (около 500);
* сохранение результатов в outputs/;
* автоматическая генерация метрик в формате .csv;
* расчет precision, recall, accuracy и средней скорости выполнения;
* визуализация примеров с bounding box лиц в Jupyter Notebook.

## Структура проекта

```
facetest/
│
├── images/                 # Подмножество WIDER FACE
├── outputs/
│   ├── dnn/                # Результаты работы DNN
│   ├── haar/               # Результаты работы Haar Cascade
│   ├── dnn_metrics.csv     # Метрики для DNN
│   ├── haar_metrics.csv    # Метрики для Haar
│   └── groundtruth.csv     # "Золотой стандарт" (количество лиц по разметке WIDER FACE)
│
├── scripts/
│   ├── detect_dnn.py       # Запуск DNN
│   ├── detect_haar.py      # Запуск Haar Cascade
│
├── groundtruth.csv         # "Золотой стандарт" (количество лиц по разметке WIDER FACE)
├── amain.ipynb             # Jupyter Notebook с расчетом метрик
└── README.txt              # Этот файл
```

## Как запустить

1. Установить зависимости:

```
pip install -r requirements.txt
```

2. Запустить детекторы:

```
scripts/detect_dnn.py
scripts/detect_haar.py
```

Результаты сохраняются в папку outputs/ с отрисованными bounding box и метриками .csv.

3. Открыть Jupyter Notebook:

```
amain.ipynb
```

В ноутбуке можно:

* сравнить precision / recall / accuracy двух методов;
* визуализировать примеры;
* построить графики.

## Результаты

| Метод        | Precision | Recall | Accuracy | Среднее время (сек/изобр.) |
| ------------ | --------- | ------ | -------- | -------------------------- |
| Haar Cascade | 0.066     | 0.014  | 0.190    | \~0.02                     |
| DNN (SSD)    | 0.326     | 0.024  | 0.332    | \~0.03                     |

Выводы:

* Haar Cascade показывает очень низкие результаты, чувствителен к освещению, позам и масштабу.
* DNN (ResNet-SSD) работает лучше, но также упускает множество лиц на сложных сценах.
* Для реальных задач WIDER FACE требуются более современные модели (RetinaFace, SCRFD, YOLOv8-face).

# OpenCV 5 Practice

Практический проект по Computer Vision на Python и OpenCV 5.

## Цель

Изучение компьютерного зрения с перспективой применения в UAV и Robotics.

## Технологии

- Python 3.12+
- OpenCV 5.0
- NumPy
- pytest
- pytest-cov
- GitHub Actions
- Ubuntu 24.04 / WSL2
- Docker

## Установка

1. Клонировать репозиторий.
2. Создать виртуальное окружение:

   `python3 -m venv .venv`

3. Активировать:

   `source .venv/bin/activate`

4. Установить проект и зависимости для разработки:

   `python -m pip install -e ".[dev]"`

## Реализованные функции

Модуль `opencv_practice.image_utils`:

- `convert_to_grayscale()` — преобразование цветного BGR-изображения в оттенки серого.
- `gaussian_blur()` — сглаживание изображения гауссовым фильтром.
- `median_blur()` — медианная фильтрация изображения.
- `bilateral_filter()` — двусторонняя фильтрация с сохранением границ.
- `non_local_means_denoising()` — шумоподавление методом Non-Local Means.
- `erode_image()` — уменьшение светлых областей объектов.
- `dilate_image()` — расширение светлых областей объектов.
- `opening_image()` — удаление небольших светлых шумовых областей.
- `closing_image()` — заполнение небольших тёмных отверстий и разрывов.
- `detect_edges()` — обнаружение границ изображения алгоритмом Canny.
- `create_blank_image()` — создание пустого изображения с заданными размерами и цветом.
- `get_image_info()` — получение размеров, количества каналов и типа данных изображения.
- `save_image()` — сохранение изображения на диск.
- `load_image()` — загрузка изображения с диска с обработкой ошибок.
- `resize_image()` — изменение размера изображения.
- `split_color_channels()` — разделение BGR-изображения на синий, зелёный и красный каналы.

## Пример использования

```python
from opencv_practice.image_utils import (
    convert_to_grayscale,
    create_blank_image,
    detect_edges,
    get_image_info,
    load_image,
    resize_image,
    save_image,
    split_color_channels,
)

image = create_blank_image(640, 480, color=(255, 0, 0))
save_image("outputs/example.png", image)

loaded = load_image("outputs/example.png")
resized = resize_image(loaded, 320, 240)
save_image("outputs/resized.png", resized)

grayscale = convert_to_grayscale(loaded)
save_image("outputs/grayscale.png", grayscale)

blue, green, red = split_color_channels(loaded)
save_image("outputs/blue.png", blue)
save_image("outputs/green.png", green)
save_image("outputs/red.png", red)

edges = detect_edges(loaded)
save_image("outputs/edges.png", edges)

print(get_image_info(loaded))
```

## Эксперимент: обнаружение границ Canny

Проверено влияние порогов Canny на обнаружение геометрических объектов.

| Threshold1 | Threshold2 | Контурные пиксели |
|---:|---:|---:|
| 5 | 20 | 3354 |
| 30 | 60 | 3354 |
| 50 | 100 | 2614 |
| 100 | 200 | 2614 |

![Сравнение результатов Canny при разных порогах](outputs/canny_threshold_comparison.png)

При порогах 5/20 и 30/60 обнаружены контуры всех объектов.
При 50/100 и 100/200 отсутствует контур синего прямоугольника.

**Вывод:** слишком высокие пороги Canny могут приводить к потере слабоконтрастных границ. Для тестового изображения выбраны пороги 30/60.

## Эксперимент: сравнение методов фильтрации

Для тестового изображения создан искусственный гауссовский шум
со стандартным отклонением 20. Сравнены четыре метода фильтрации и исходное зашумлённое изображение.

| Метод | Параметры | MSE относительно оригинала |
|---|---|---:|
| Noisy | σ = 20 | 326.48 |
| Gaussian Blur | kernel = (5, 5) | 96.17 |
| Median Blur | kernel = 5 | 41.94 |
| Bilateral Filter | d = 9, σColor = 75, σSpace = 75 | 31.08 |
| Non-Local Means | h = 20, hColor = 20, template = 5, search = 21 | 31.77 |

![Сравнение методов фильтрации](outputs/filter_comparison.png)

**Вывод:** Bilateral Filter показал минимальную MSE на этом тесте.
Оптимизированный Non-Local Means дал близкий результат.
Gaussian Blur сильнее сгладил детали, а Median Blur заметно уменьшил шум.

Результаты относятся к данному изображению и заданному уровню
искусственного шума; на других изображениях соотношение методов
может отличаться.
## Эксперимент: морфологические операции

Создана синтетическая бинарная маска с белым прямоугольником,
двумя небольшими шумовыми точками и двумя тёмными отверстиями.
Для всех операций использовано ядро 5×5 и одна итерация.

| Операция | Количество белых пикселей |
|---|---:|
| Original | 19600 |
| Erosion | 18398 |
| Dilation | 20834 |
| Opening | 19582 |
| Closing | 19618 |

![Сравнение морфологических операций](outputs/morphological_comparison.png)

**Вывод:** Erosion уменьшает объекты, Dilation расширяет их.
Opening удаляет небольшие светлые шумовые области, а Closing
заполняет небольшие тёмные отверстия.

## Тестирование

Запуск тестов с проверкой покрытия:

`python -m pytest --cov --cov-report=term-missing`

Текущий результат:

- 160 автоматических теста.
- 100% покрытия исходного кода.
- Минимальный порог покрытия — 100%.

GitHub Actions автоматически запускает тесты при push и pull request в `main`.

## Структура проекта

- `src/opencv_practice/` — исходный код.
- `tests/` — автоматические тесты.
- `data/` — исходные изображения.
- `outputs/` — результаты обработки.
- `notebooks/` — эксперименты.
- `docs/` — документация.
- `.github/workflows/` — CI.

## Учебная программа

1. Основы OpenCV и работа с изображениями.
2. Цветовые пространства и преобразования.
3. Фильтрация и обнаружение границ.
4. Обработка видео.
5. Контуры и детектирование признаков.
6. YOLO и трекинг объектов.
7. Visual Odometry и SLAM.
8. Интеграция с ROS 2 и PX4.

## Документация

- https://docs.opencv.org/5.0/py_tutorials/py_tutorials.html
- https://numpy.org/doc/
- https://docs.pytest.org/
- https://pytest-cov.readthedocs.io/

## Прогресс

- [x] Настройка Ubuntu, WSL2, Docker и VS Code
- [x] Установка OpenCV 5
- [x] Модуль базовых операций с изображениями
- [x] Загрузка и сохранение изображений
- [x] 160 автоматических теста
- [x] Покрытие кода 100%
- [x] Обнаружение границ алгоритмом Canny
- [x] Фильтрация: Gaussian Blur, Median Blur, Bilateral Filter и Non-Local Means
- [x] GitHub Actions CI
- [ ] Практика с реальными изображениями

## License

MIT

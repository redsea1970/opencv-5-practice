# OpenCV 5 Practice

Практический проект по Computer Vision на Python и OpenCV 5.

## Цель

Изучение компьютерного зрения с перспективой применения в UAV и Robotics.

## Технологии

- Python 3.12+
- OpenCV 5.0
- NumPy
- pytest
- Git
- Docker
- Ubuntu 24.04 / WSL2

## Установка

1. Клонировать репозиторий.
2. Создать окружение: `python3 -m venv .venv`
3. Активировать: `source .venv/bin/activate`
4. Установить зависимости: `pip install -r requirements.txt`

## Тесты

Запуск: `pytest`

## Структура

- `src/opencv_practice/` — исходный код
- `tests/` — автоматические тесты
- `data/` — исходные изображения
- `outputs/` — результаты обработки
- `notebooks/` — эксперименты
- `docs/` — документация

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

## Прогресс

- [x] Настройка Ubuntu, WSL2, Docker и VS Code
- [x] Установка OpenCV 5
- [x] Первый модуль обработки изображений
- [x] Девять автоматических тестов
- [ ] Практика с реальными изображениями

## License

MIT

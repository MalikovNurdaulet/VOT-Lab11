
<div align="center">

# 🌐 Лабораторная работа № 11

### Веб-сервис для модели машинного обучения: Pydantic и FastAPI

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-E92063?logo=pydantic&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Git](https://img.shields.io/badge/Git-F05032?logo=git&logoColor=white)

**Студент:** Маликов Нурдаулет  
**Тема:** Воспроизводимый ML-проект в Git  
**Специальность:** Прикладная статистика и Data Science  
**Проверил(а):** Тихонова О. А.  
**Репозиторий:** [MalikovNurdaulet/PAD-Lab11](https://github.com/MalikovNurdaulet/PAD-Lab11)

</div>

---

## 📑 Навигация

- [1. Цель работы](#1-цель-работы)
- [2. Задачи работы](#2-задачи-работы)
- [3. Краткие теоретические сведения](#3-краткие-теоретические-сведения)
- [4. Подготовка окружения](#4-подготовка-окружения)
- [5. Практическая часть](#5-практическая-часть)
- [6. Контрольные вопросы](#6-контрольные-вопросы)
- [7. Заключение](#7-заключение)

---

## 1. Цель работы
Научиться превращать готовую модель машинного обучения в веб-сервис — программу, которая 
принимает данные по сети и возвращает прогноз. Вы опишете входные данные с помощью 
Pydantic, создадите приложение FastAPI с двумя адресами (/health и /predict), проверите его в 
браузере и сохраните результат в Git.

## 2. Что вы научитесь делать
1. Устанавливать библиотеки проекта командой uv. 
2. Запускать готовую модель и получать от неё прогноз. 
3. Описывать данные с помощью Pydantic. 
4. Создавать схему входных данных для модели. 
5. Создавать приложение FastAPI. 
6. Делать эндпоинты /health и /predict. 
7. Проверять сервис на странице /docs. 
8. Отличать корректный запрос от некорректного по коду ответа. 
9. Выносить настройки в файл .env (повтор за преподавателем). 
10. Загружать модель при запуске сервиса через lifespan (повтор за преподавателем). 
11. Сохранять результат работы в Git.

## 3. Теория

### 3.1.  Что такое модель

Модель — программа, которая научилась на примерах. Наша модель изучила 600 объявлений об 
аренде квартир в Астане, и для каждого объявления знала ответ: сдали квартиру за 14 дней или 
нет. Теперь по описанию новой квартиры (район, площадь, цена, число фото и т. д.) она выдаёт 
вероятность — число от 0 до 1:  
• 0,1 — скорее всего, быстро не сдадут;   
• 0,5 — шансы примерно равны;   
• 0,8 — скорее всего, сдадут за две недели.   
Характеристики квартиры, по которым модель делает прогноз, называются признаками. 
У нашей модели их десять. После обучения модель сохранена в файл models/model.joblib. 
Сам по себе файл ничего не делает. 
Чтобы получить прогноз, нужна программа на Python, которая загрузит файл и передаст ему данные.


## 4. Подготовка окружения

### 4.1. Используемые технологии

| Технология | Назначение |
|---|---|
| Python 3.13 | Язык программирования |
| uv | Управление зависимостями |
| FastAPI | Разработка REST API |
| Pydantic | Валидация данных |
| Uvicorn | ASGI-сервер |
| scikit-learn | Машинное обучение |
| pytest | Автоматизированное тестирование |
| Git / GitHub | Контроль версий |

### 4.2. Набор данных
| Характеристика | Значение |
|---|---|
| Количество наблюдений | 600 |
| Количество столбцов | 13 |
| Количество признаков модели | 10 |
| Целевая переменная | rented_14 |
| Тип задачи | Бинарная классификация |
| Доля положительного класса | 34% |
| Модель | Random Forest |
| Город | Астана |

### 4.3. Проект и Git
```text
astana-rent-service/
├── pyproject.toml              # Список зависимостей проекта
├── uv.lock                     # Зафиксированные версии библиотек
├── .python-version             # Версия Python (3.12)
├── .env.example                # Шаблон переменных окружения
├── .env                        # Локальные настройки (не входит в Git)
├── .gitignore                  # Список исключений Git
├── train.py                    # Обучение модели машинного обучения
├── pydantic_demo.py            # Демонстрация возможностей Pydantic (шаг 3)
│
├── data/
│   └── astana_rent_class_1.csv  # Исходный набор данных
│
├── models/                     # Обученные модели (шаг 2)
│   └── model.joblib            # Сохранённая модель Random Forest
│
├── app/                        # Основной пакет приложения
│   ├── __init__.py             # Инициализация пакета Python
│   ├── predictor.py            # Класс RentalPredictor
│   ├── schemas.py              # Схема входных данных (шаг 4)
│   ├── config.py               # Конфигурация приложения (шаг 9)
│   └── main.py                 # FastAPI и эндпоинты (шаги 5–6, 9–10)
│
└── tests/                      # Автоматизированное тестирование
    ├── __init__.py             # Инициализация пакета тестов
    └── test_api.py             # Тестирование API (шаги 8 и 10)
```

## Кейс
Агентство недвижимости в Астане хочет подсказывать владельцам квартир прямо в форме подачи 
объявления: какова вероятность сдать квартиру за две недели при такой цене и таком количестве 
фото. Аналитик уже обучил модель на объявлениях за август и сентябрь, но она живёт только в его 
ноутбуке. Ваша задача — превратить модель в веб-сервис с понятным контрактом: он отвечает на 
запросы сайта, принимает объявления без года постройки или сведений о мебели, отклоняет 
некорректные данные и проверен простыми тестами. Его должен смочь запустить коллега, а в 
следующей работе — облачный сервер. 


## 5. Практическая часть

### 5.1. Шаг 1. Установка зависимостей

Для подготовки окружения используются следующие команды:

```bash
uv sync
uv add fastapi uvicorn
uv add --dev pytest httpx
```

#### Результат
```console
PS C:\Users\User\Projects\vot-lab11> cp .env.example .env 
PS C:\Users\User\Projects\vot-lab11> uv sync 
    Resolved 12 packages in 4ms
    Prepared 11 packages in 5.36s
    Installed 11 packages in 447ms
    + cloudpickle==3.1.3
    + joblib==1.6.0
    + narwhals==2.29.0
    + numpy==2.5.5
    + pandas==3.1.1
    + python-dateutil==4.0.0
    + python-dotenv==1.2.4
    + scikit-learn==1.9.1
    + scipy==1.18.1
    + threadpoolctl==3.8.0
    + tzdata==2026.6
PS C:\Users\User\Projects\vot-lab11> uv add fastapi uvicorn 
    Resolved 26 packages in 1.08s
    Prepared 14 packages in 734ms
    Installed 14 packages in 52ms
    + annotated-doc==0.0.7
    + annotated-types==0.8.0
    + anyio==4.16.0
    + click==8.5.1
    + fastapi==0.168.0
    + h11==0.16.0
    + idna==3.22
    + opentelemetry-api==1.46.1
    + pydantic==2.14.4
    + pydantic-core==2.50.5
    + starlette==1.10.0
    + typing-extensions==4.16.0
    + typing-inspection==0.4.5
    + uvicorn==0.56.0
PS C:\Users\User\Projects\vot-lab11> uv add --dev pytest httpx
    Resolved 35 packages in 740ms
    Prepared 9 packages in 818ms
    Installed 9 packages in 99ms
    + certifi==2026.11.20
    + colorama==0.4.6
    + httpcore==1.0.9
    + httpx==0.29.0
    + iniconfig==2.3.1
    + packaging==26.4
    + pluggy==1.7.0
    + pygments==2.21.0
    + pytest==9.2.0
```


### 5.2. Шаг 2. Запуск готовой модели
#### 1. Обучение модели

Для обучения используется предоставленный скрипт `train.py`.

```console
uv run train.py
```

В качестве алгоритма классификации используется Random Forest.

Разделение данных осуществляется по времени, что позволяет
приблизить условия тестирования к реальному прогнозированию
на новых объявлениях.

| Характеристика | Значение |
| :--- | ---: |
| Общее количество наблюдений | 600 |
| Обучающая выборка | 477 |
| Тестовая выборка | 123 |
| Количество признаков | 10 |
| Доля положительного класса | 34% |
| Временная граница | 2026-09-19 |

#### 2. Оценка качества модели

| n_estimators | ROC-AUC | Accuracy |
| ---: | ---: | ---: |
| 50 | 0.689 | 0.772 |
| **100** | **0.711** | **0.813** |
| 200 | 0.687 | 0.789 |
| Baseline | 0.500 | 0.748 |

**Анализ результатов:**

- Оптимальное количество деревьев — 100.
- Максимальное значение ROC-AUC — 0.711.
- Максимальная Accuracy — 81,3%.
- Правильно классифицировано 100 из 123 наблюдений.
- Прирост Accuracy относительно Baseline — 6,5 п.п.
- Результаты подтверждены повторным независимым запуском.

Лучшее значение: n_estimators=100
Модель сохранена: models\model.joblib

```console
PS C:\Users\User\Projects\vot-lab11> uv run python
    Python 3.13.16 (tags/v3.13.16:cbc944f, Sep 30 2026, 19:17:50) [MSC v.1944 64 bit (AMD64)] on win32
    Type "help", "copyright", "credits" or "license" for more information.
    Ctrl click to launch VS Code Native REPL (https://aka.ms/python-native-repl)
    >>> from app.predictor import RentalPredictor
    ... p = RentalPredictor("models/model.joblib")
    ... print(p.features)
    ... 
    ['district', 'rooms', 'area', 'floor', 'floors', 'year', 'furniture', 'dist_center', 'price', 'photos']
    >>> flat = {
    ...     "district": "Есиль",
    ...     "rooms": 1,
    ...     "area": 33.1,
    ...     "floor": 2,
    ...     "floors": 16,
    ...     "year": 1994,
    ...     "furniture": "yes",
    ...     "dist_center": 3.3,
    ...     "price": 165000,
    ...     "photos": 1
    ... }
    >>> print(round(p.predict(flat), 3))
    0.164
    >>> print(round(p.predict({
    ...     **flat,
    ...     "year": None,
    ...     "furniture": None
    ... }), 3))
    0.161
    >>> print(round(p.predict({
    ...     **flat,
    ...     "price": 110000,
    ...     "photos": 15
    ... }), 3))
    0.376
```
#### Результаты прогнозирования

| № | Сценарий | Вероятность | Прогноз |
| ---: | :--- | ---: | :---: |
| 1 | Исходное объявление | 16,35% | False |
| 2 | Без года постройки и мебели | 16,11% | False |
| 3 | Снижение цены до 110 000 ₸ и увеличение числа фото до 15 | 37,56% | False |
| 4 | Опечатка `photo` вместо `photos` | 25,13% | False |



### 5.3. 3. Знакомство с Pydantic

**Цель:** изучить механизмы валидации входных данных,
автоматического преобразования типов и обработки
исключений с использованием библиотеки Pydantic.

**Результат:**

```console
PS C:\Users\User\Projects\vot-lab11> uv run pydantic_demo.py 
    district='Есиль' rooms=2 price=165000.0 year=None
    {'district': 'Есиль', 'rooms': 2, 'price': 165000.0, 'year': None}
    Ошибок: 2
    ('rooms',) Input should be a valid integer, unable to parse string as an integer
    ('price',) Input should be greater than 0
PS C:\Users\User\Projects\vot-lab11> uv run pydantic_demo.py
    district='Есиль' rooms=2 price=165000.0 year=None
    {'district': 'Есиль', 'rooms': 2, 'price': 165000.0, 'year': None}
    Ошибок: 2
    ('rooms',) Input should be greater than or equal to 1
    ('price',) Input should be greater than 0
```

### 5.4. Шаг 4. Схема входных данных 
#### Описание входных признаков

| Признак | Тип данных | Ограничение | Обязательное |
| :--- | :--- | :--- | :---: |
| district | Literal | Один из пяти районов | Да |
| rooms | int | От 1 до 6 | Да |
| area | float | > 0 | Да |
| floor | int | ≥ 1 | Да |
| floors | int | ≥ 1 | Да |
| year | int или None | Без ограничения диапазона | Нет |
| furniture | Literal или None | yes, no, None | Нет |
| dist_center | float | ≥ 0 | Да |
| price | float | > 0 | Да |
| photos | int | ≥ 0 | Да |

**Результат:**

```console
PS C:\Users\User\Projects\vot-lab11> uv run python
    Python 3.13.16 (tags/v3.13.16:cbc944f, Sep 30 2026, 19:17:50) [MSC v.1944 64 bit (AMD64)] on win32
    Type "help", "copyright", "credits" or "license" for more information.
    Ctrl click to launch VS Code Native REPL (https://aka.ms/python-native-repl)
    >>> from app.schemas import RentalRequest
    >>> req = RentalRequest(
    ...     district="Есиль",
    ...     rooms="1",
    ...     area=33.1,
    ...     floor=2,
    ...     floors=16,
    ...     dist_center=3.3,
    ...     price="165000",
    ...     photos=1
    ... )
    ... 
    ... print(req)
    ... print(req.model_dump())
    ... 
    district='Есиль' rooms=1 area=33.1 floor=2 floors=16 year=None furniture=None dist_center=3.3 price=165000.0 photos=1
    {'district': 'Есиль', 'rooms': 1, 'area': 33.1, 'floor': 2, 'floors': 16, 'year': None, 'furniture': None, 'dist_center': 3.3, 'price': 165000.0, 'photos': 1}
    >>> RentalRequest(
    ...     district="Есиль",
    ...     rooms=1,
    ...     area=33.1,
    ...     floor=2,
    ...     floors=16,
    ...     dist_center=3.3,
    ...     price=165000,
    ...     photo=15
    ... )
    Traceback (most recent call last):
    File "<python-input-2>", line 1, in <module>
        RentalRequest(
        ~~~~~~~~~~~~~^
            district="Есиль",
            ^^^^^^^^^^^^^^^^^
        ...<6 lines>...
            photo=15
            ^^^^^^^^
        )
        ^
    File "C:\Users\User\Projects\vot-lab11\.venv\Lib\site-packages\pydantic\main.py", line 280, in __init__
        validated_self = self.__pydantic_validator__.validate_python(data, self_instance=self)
    pydantic_core._pydantic_core.ValidationError: 1 validation error for RentalRequest
    photos
    Field required [type=missing, input_value={'district': 'Есиль'...e': 165000, 'photo': 15}, input_type=dict]
        For further information visit https://errors.pydantic.dev/2.14/v/missing
    >>> exit()
```

### 5.5. Шаг 5. Приложение FastAPI и /health  
#### 1. Создание приложения FastAPI
```python
from fastapi import FastAPI


app = FastAPI(title="Аренда в Астане: сдадут ли за 14 дней")


@app.get("/health")
def health():
    return {"status": "ok"}
```
#### 2. Запуск сервера Uvicorn
```console
uv run uvicorn app.main:app --reload --port 8000
```

| Параметр | Назначение |
| :--- | :--- |
| `uv run` | Запуск внутри виртуального окружения |
| `app.main` | Модуль приложения |
| `:app` | Экземпляр FastAPI |
| `--reload` | Автоматический перезапуск при изменении кода |
| `--port 8000` | Порт веб-сервера |

**Результат запуска:**

```console
PS C:\Users\User\Projects\vot-lab11> uv run uvicorn app.main:app --reload --port 8000
    INFO:     Will watch for changes in these directories: ['C:\\Users\\User\\Projects\\vot-lab11']
    INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
    INFO:     Started reloader process [22368] using StatReload
    INFO:     Started server process [22224]
    INFO:     Waiting for application startup.
    INFO:     Application startup complete.
```

#### 3. Проверка эндпоинта GET /health
```console
PS C:\Users\User\Projects> curl.exe http://localhost:8000/health
    {"status":"ok"}
PS C:\Users\User\Projects> curl.exe -i http://localhost:8000/health
    HTTP/1.1 200 OK
    date: Wed, 16 Dec 2026 17:01:03 GMT
    server: uvicorn
    content-length: 15
    content-type: application/json

    {"status":"ok"}
```

#### 4. Проверка через браузер

Проверена доступность эндпоинта по адресу:

http://localhost:8000/health

<div align="center">

![Запуск сервера Uvicorn](assets/output1.png)

</div>  


```console
    INFO:     Shutting down
    INFO:     Waiting for application shutdown.
    INFO:     Application shutdown complete.
    INFO:     Finished server process [22224]
    INFO:     Stopping reloader process [22368]
```


### 5.6. Шаг 6.  Эндпоинт /predict 
#### 1. Реализация эндпоинта
```python
from fastapi import FastAPI
from app.predictor import RentalPredictor
from app.schemas import RentalRequest
app = FastAPI(title="Аренда в Астане: сдадут ли за 14 дней")
predictor = RentalPredictor("models/model.joblib")
@app.get("/health")
def health():
    return {"status": "ok"}
@app.post("/predict")
def predict(req: RentalRequest):
    proba = predictor.predict(req.model_dump())

    return {
        "rented_proba": round(proba, 3),
        "rented_14": proba >= 0.5
    }
```
#### 2. Проверка работоспособности

Запуск сервера:
```bash
PS C:\Users\User\Projects\vot-lab11> uv run uvicorn app.main:app --reload --port 8000
    INFO:     Will watch for changes in these directories: ['C:\\Users\\User\\Projects\\vot-lab11']
    INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
    INFO:     Started reloader process [24360] using StatReload
    INFO:     Started server process [17928]
    INFO:     Waiting for application startup.
    INFO:     Application startup complete.
```

**Ответ сервера:**
```bash
PS C:\Users\User\Projects> curl.exe -X POST http://localhost:8000/predict `
    >>     -H "Content-Type: application/json" `
    >>     -d '{\"district\":\"Есиль\",\"rooms\":1,\"area\":33.1,\"floor\":2,\"floors\":16,\"year\":1994,\"furniture\":\"yes\",\"dist_center\":3.3,\"price\":165000,\"photos\":1}'
    {"rented_proba":0.164,"rented_14":false}
```

| Поле ответа | Тип | Значение | 
| :--- | :--- | :--- |
| rented_proba | float | 0.164 | 
| rented_14 | bool | false |

```console
INFO:     127.0.0.1:59706 - "POST /predict HTTP/1.1" 200 OK

INFO:     Shutting down
INFO:     Waiting for application shutdown.
INFO:     Application shutdown complete.
INFO:     Finished server process [17928]
INFO:     Stopping reloader process [24360]
```


### 5.7. Шаг 7. Проверка через /docs
#### 1. документация API

```console
PS C:\Users\User\Projects\vot-lab11> uv run uvicorn app.main:app --reload --port 8000                                     
    INFO:     Will watch for changes in these directories: ['C:\\Users\\User\\Projects\\vot-lab11']
    INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
    INFO:     Started reloader process [16272] using StatReload
    INFO:     Started server process [640]
    INFO:     Waiting for application startup.
    INFO:     Application startup complete.
```
http://localhost:8000/docs#/

#### 2. Проверка корректного запроса
```json
{
    "district": "Есиль",
    "rooms": 1,
    "area": 33.1,
    "floor": 2,
    "floors": 16,
    "year": 1994,
    "furniture": "yes",
    "dist_center": 3.3,
    "price": 165000,
    "photos": 1
}
```
<div align="center">
![Корректный запрос](assets/output2.png)
</div>

#### 3. Проверка некорректного запроса
```json
{
    "district": "Есиль",
    "rooms": 1,
    "area": 33.1,
    "floor": 2,
    "floors": 16,
    "year": 1994,
    "furniture": "yes",
    "dist_center": 3.3,
    "price": -1,
    "photos": 1
}
```
<div align="center">

![Некорректный запрос](assets/output3.png)

</div>

#### 4.  анализ результатов
| Критерий | Корректный запрос | Некорректный запрос |
| :--- | :--- | :--- |
| Стоимость аренды | 165 000 ₸ | -1 ₸ |
| HTTP-код | 200 | 422 |
| Валидация Pydantic | Успешна | Неуспешна |
| Вызов модели | Да | Нет |
| Результат | Вероятность 0.164 | Ошибка валидации |

#### 5. Изучение схемы RentalRequest ValidationError
<div align="center">

![Схема RentalRequest](assets/output4.png)

</div>

### 5.8. Шаг 8. Корректный и некорректный запрос
#### 1.  Без необязательных полей

```console
PS C:\Users\User\Projects> curl.exe -X POST http://localhost:8000/predict `
>>     -H "Content-Type: application/json" `
>>     -d '{\"district\":\"Есиль\",\"rooms\":1,\"area\":33.1,\"floor\":2,\"floors\":16,\"dist_center\":3.3,\"price\":165000,\"photos\":1}'

{"rented_proba":0.161,"rented_14":false}
```

#### 2. Ошибочные данные: чужой район, комнаты словом, отрицательная цена
```console
PS C:\Users\User\Projects> curl.exe -X POST http://localhost:8000/predict `
    >>     -H "Content-Type: application/json" `
    >>     -d '{\"district\":\"Медеу\",\"rooms\":\"две\",\"area\":33.1,\"floor\":2,\"floors\":16,\"dist_center\":3.3,\"price\":-1,\"photos\":1}'

    {"detail":[
        {"type":"literal_error","loc":["body","district"],
            "msg":"Input should be 'Алматы', 'Байконур', 'Есиль', 'Нура' or 'Сарыарка'","input":"Медеу",
            "ctx":{"expected":"'Алматы', 'Байконур', 'Есиль', 'Нура' or 'Сарыарка'"}},  
        {"type":"int_parsing","loc":["body","rooms"],
            "msg":"Input should be a valid integer, unable to parse string as an integer","input":"две"},  
        {"type":"greater_than","loc":["body","price"],
            "msg":"Input should be greater than 0","input":-1,
            "ctx":{"gt":0.0}}  
    ]}
```

#### 3. Проверка HTTP-методов и маршрутизации
```console
PS C:\Users\User\Projects> curl.exe -i http://localhost:8000/predict
    HTTP/1.1 405 Method Not Allowed
    date: Wed, 16 Dec 2026 18:40:41 GMT
    server: uvicorn
    allow: POST
    content-length: 31
    content-type: application/json

    {"detail":"Method Not Allowed"}
    
 PS C:\Users\User\Projects> curl.exe -i http://localhost:8000/unknown
    HTTP/1.1 404 Not Found
    date: Wed, 16 Dec 2026 18:41:03 GMT
    server: uvicorn
    content-length: 22
    content-type: application/json

    {"detail":"Not Found"}
```
#### 4. Сравнение HTTP-кодов
| Код | Название | Причина |
| ---: | :--- | :--- |
| 200 | OK | Запрос успешно обработан |
| 404 | Not Found | Эндпоинт отсутствует |
| 405 | Method Not Allowed | HTTP-метод не поддерживается |
| 422 | Unprocessable Entity | Ошибка валидации данных |

#### 5. Автоматизированное тестирование API
```console
PS C:\Users\User\Projects\vot-lab11> uv run pytest -q tests
    ...                                                                                                                                                                          [100%]
    ================================================================================ warnings summary =================================================================================
    .venv\Lib\site-packages\fastapi\testclient.py:1
    C:\Users\User\Projects\VOT-Lab11\.venv\Lib\site-packages\fastapi\testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
        from starlette.testclient import TestClient as TestClient  # noqa

    -- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
    3 passed, 1 warning in 1.62s
    
PS C:\Users\User\Projects\vot-lab11> uv run pytest -v tests
    =============================================================================== test session starts ===============================================================================
    platform win32 -- Python 3.13.16, pytest-9.2.0, pluggy-1.7.0 -- C:\Users\User\Projects\VOT-Lab11\.venv\Scripts\python.exe
    cachedir: .pytest_cache
    rootdir: C:\Users\User\Projects\vot-lab11
    configfile: pyproject.toml
    plugins: anyio-4.16.0
    collected 3 items                                                                                                                                                                  

    tests/test_api.py::test_health PASSED                                                                                                                                        [ 33%]
    tests/test_api.py::test_predict_ok PASSED                                                                                                                                    [ 66%]
    tests/test_api.py::test_predict_invalid PASSED 
    ================================================================================ warnings summary =================================================================================
    .venv\Lib\site-packages\fastapi\testclient.py:1
    C:\Users\User\Projects\VOT-Lab11\.venv\Lib\site-packages\fastapi\testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
        from starlette.testclient import TestClient as TestClient  # noqa

    -- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
    ========================================================================== 3 passed, 1 warning in 1.43s ===========================================================================
```

#### 7. Эксперимент с ошибочным тестом

```console
PS C:\Users\User\Projects\vot-lab11> uv run pytest -q tests
    ..F                                                                                                                                                                          [100%]
    ==================================================================================== FAILURES =====================================================================================
    ______________________________________________________________________________ test_predict_invalid _______________________________________________________________________________

        def test_predict_invalid():
            r = client.post("/predict", json={**GOOD, "price": -1})
        
    >       assert r.status_code == 200
    E       assert 422 == 200
    E        +  where 422 = <Response [422 Unprocessable Entity]>.status_code

    tests\test_api.py:37: AssertionError
    ================================================================================ warnings summary =================================================================================
    .venv\Lib\site-packages\fastapi\testclient.py:1
    C:\Users\User\Projects\VOT-Lab11\.venv\Lib\site-packages\fastapi\testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
        from starlette.testclient import TestClient as TestClient  # noqa

    -- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
    ============================================================================= short test summary info =============================================================================
    FAILED tests/test_api.py::test_predict_invalid - assert 422 == 200
    1 failed, 2 passed, 1 warning in 1.52s
```

### 5.9. Шаг 9. Настройки Settings и .env
#### 1. Установка библиотеки
```console
PS C:\Users\User\Projects\vot-lab11> uv add pydantic-settings
    Resolved 36 packages in 710ms
    Prepared 1 package in 343ms
    Installed 1 package in 12ms
    + pydantic-settings==2.16.4

PS C:\Users\User\Projects\vot-lab11> uv pip show pydantic-settings
    Name: pydantic-settings
    Version: 2.16.4
    Location: C:\Users\User\Projects\vot-lab11\.venv\Lib\site-packages
    Requires: pydantic, python-dotenv, typing-extensions, typing-inspection
    Required-by:
```
#### 2. Конфигурационный файл
```python
DATA_PATH=data/astana_rent_class_1.csv
MODEL_PATH=models/model.joblib
```
#### 3. Создание класса Settings
| Компонент | Назначение |
| :--- | :--- |
| BaseSettings | Загрузка и валидация настроек |
| SettingsConfigDict | Настройка конфигурации |
| env_file | Определение файла переменных окружения |
| extra="ignore" | Игнорирование дополнительных переменных в .env |
| model_path | Путь к обученной модели |

#### 4. Проверка загрузки настроек
```console
PS C:\Users\User\Projects\vot-lab11> uv run python
    Python 3.13.16 (tags/v3.13.16:cbc944f, Sep 30 2026, 19:17:50) [MSC v.1944 64 bit (AMD64)] on win32
    Type "help", "copyright", "credits" or "license" for more information.
    Ctrl click to launch VS Code Native REPL (https://aka.ms/python-native-repl)
    >>> from app.config import settings
    >>> print(settings)
    model_path='models/model.joblib'

    KeyboardInterrupt
    >>> exit()
```

#### 6. Эксперимент без extra="ignore"
```console
PS C:\Users\User\Projects\vot-lab11> uv run python
    Python 3.13.16 (tags/v3.13.16:cbc944f, Sep 30 2026, 19:17:50) [MSC v.1944 64 bit (AMD64)] on win32
    Type "help", "copyright", "credits" or "license" for more information.
    Ctrl click to launch VS Code Native REPL (https://aka.ms/python-native-repl)
    >>> from app.config import settings
    Traceback (most recent call last):
    File "<python-input-0>", line 1, in <module>
        from app.config import settings
    File "C:\Users\User\Projects\vot-lab11\app\config.py", line 15, in <module>
        settings = Settings()
    File "C:\Users\User\Projects\vot-lab11\.venv\Lib\site-packages\pydantic_settings\main.py", line 292, in __init__
        super().__init__(**__pydantic_self__.__class__._settings_build_values(sources, init_kwargs))
        ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    File "C:\Users\User\Projects\vot-lab11\.venv\Lib\site-packages\pydantic\main.py", line 280, in __init__
        validated_self = self.__pydantic_validator__.validate_python(data, self_instance=self)
    pydantic_core._pydantic_core.ValidationError: 1 validation error for Settings
    data_path

    Extra inputs are not permitted [type=extra_forbidden, input_value='data/astana_rent_class_1.csv', input_type=str]
        For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
    >>> exit()
```
#### 7. Интеграция настроек с веб-сервисом
**До изменения:**
```python
predictor = RentalPredictor("models/model.joblib")
```
**После изменения:**

```python
from app.config import settings

predictor = RentalPredictor(settings.model_path)
```

| Критерий | До изменения | После изменения |
| :--- | :--- | :--- |
| Хранение пути | В коде | В конфигурации |
| Изменение пути | Редактирование кода | Редактирование .env |
| Централизованное управление | Нет | Да |


#### 8.  Тестирование
```console
PS C:\Users\User\Projects\vot-lab11> uv run pytest -q tests
    ...                                                                                                                                                                                                      [100%]
    ============================================================================================== warnings summary ===============================================================================================
    .venv\Lib\site-packages\fastapi\testclient.py:1
    C:\Users\User\Projects\VOT-Lab11\.venv\Lib\site-packages\fastapi\testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
        from starlette.testclient import TestClient as TestClient  # noqa

    -- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
    3 passed, 1 warning in 1.43s
```
### 5.10. Шаг 10. Загрузка модели через lifespan
#### 1. Реализация механизма lifespan
Файл `app/main.py` обновлён с использованием асинхронного контекстного менеджера.

#### 2. Жизненный цикл приложения
| Этап | Операция |
| :--- | :--- |
| Startup | Загрузка обученной модели |
| До yield | Инициализация ресурсов |
| yield | Обработка HTTP-запросов |
| После yield | Очистка ресурсов |
| Shutdown | Завершение работы приложения |

#### 3. Проверка запуска и остановки сервиса

**Запуск:**
```console
PS C:\Users\User\Projects\vot-lab11> uv run uvicorn app.main:app --port 8000
    INFO:     Started server process [29292]
    INFO:     Waiting for application startup.
    Модель загружена: models/model.joblib
    INFO:     Application startup complete.
    INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
    INFO:     127.0.0.1:59194 - "GET /health HTTP/1.1" 200 OK
```
**Результат:**
```console
PS C:\Users\User\Projects> curl.exe http://localhost:8000/health
    {"status":"ok","model_loaded":true}
```

**остановка:**
```console
    INFO:     Shutting down
    INFO:     Waiting for application shutdown.
    Сервис остановлен
    INFO:     Application shutdown complete.
    INFO:     Finished server process [29292]
```
#### 4. Проверка тестов
```console
    PS C:\Users\User\Projects\vot-lab11> uv run pytest -q tests
    FF.                                                                                                                                                                                                      [100%]
    ================================================================================================== FAILURES ===================================================================================================
    _________________________________________________________________________________________________ test_health _________________________________________________________________________________________________

        def test_health():
            r = client.get("/health")
        
            assert r.status_code == 200
    >       assert r.json() == {"status": "ok"}
    E       AssertionError: assert {'status': 'o...oaded': False} == {'status': 'ok'}
    E         
    E         Omitting 1 identical items, use -vv to show
    E         Left contains 1 more item:
    E         {'model_loaded': False}
    E         Use -v to get more diff

    tests\test_api.py:24: AssertionError
    _______________________________________________________________________________________________ test_predict_ok _______________________________________________________________________________________________

        def test_predict_ok():
    >       r = client.post("/predict", json=GOOD)
                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

    tests\test_api.py:28: 
    _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
    .venv\Lib\site-packages\httpx\_client.py:1144: in post
        return self.request(
    .venv\Lib\site-packages\starlette\testclient.py:518: in request
        return super().request(
    .venv\Lib\site-packages\httpx\_client.py:825: in request
        return self.send(request, auth=auth, follow_redirects=follow_redirects)
            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    .venv\Lib\site-packages\httpx\_client.py:928: in send
        raise exc
    .venv\Lib\site-packages\httpx\_client.py:922: in send
        response.read()
    .venv\Lib\site-packages\httpx\_models.py:881: in read
        self._content = b"".join(self.iter_bytes())
                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^
    .venv\Lib\site-packages\httpx\_models.py:897: in iter_bytes
        for raw_bytes in self.iter_raw():
                        ^^^^^^^^^^^^^^^
    .venv\Lib\site-packages\httpx\_models.py:951: in iter_raw
        for raw_stream_bytes in self.stream:
                                ^^^^^^^^^^^
    .venv\Lib\site-packages\httpx\_client.py:153: in __iter__
        for chunk in self._stream:
                    ^^^^^^^^^^^^
    .venv\Lib\site-packages\starlette\testclient.py:384: in iter_body
        exit_stack.close()
    ..\..\AppData\Local\Programs\Python\Python313\Lib\contextlib.py:627: in close
        self.__exit__(None, None, None)
    ..\..\AppData\Local\Programs\Python\Python313\Lib\contextlib.py:619: in __exit__
        raise exc
    ..\..\AppData\Local\Programs\Python\Python313\Lib\contextlib.py:604: in __exit__
        if cb(*exc_details):
        ^^^^^^^^^^^^^^^^
    .venv\Lib\site-packages\starlette\testclient.py:399: in close_app
        raise exception
    .venv\Lib\site-packages\anyio\from_thread.py:272: in _call_func
        retval = await retval_or_awaitable
                ^^^^^^^^^^^^^^^^^^^^^^^^^
    .venv\Lib\site-packages\starlette\testclient.py:366: in run_app
        await self.app(scope, receive, send)
    .venv\Lib\site-packages\fastapi\applications.py:1222: in __call__
        await super().__call__(scope, receive, send)
    .venv\Lib\site-packages\starlette\applications.py:96: in __call__
        await self.middleware_stack(scope, receive, send)
    .venv\Lib\site-packages\starlette\middleware\errors.py:186: in __call__
        raise exc
    .venv\Lib\site-packages\starlette\middleware\errors.py:164: in __call__
        await self.app(scope, receive, _send)
    .venv\Lib\site-packages\fastapi\telemetry\_asgi.py:164: in __call__
        await self.app(scope, receive, send)
    .venv\Lib\site-packages\fastapi\_body_limit.py:80: in __call__
        await self.app(scope, receive, send)
    .venv\Lib\site-packages\starlette\middleware\exceptions.py:63: in __call__
        await wrap_app_handling_exceptions(self.app, conn)(scope, receive, send)
    .venv\Lib\site-packages\starlette\_exception_handler.py:53: in wrapped_app
        raise exc
    .venv\Lib\site-packages\starlette\_exception_handler.py:42: in wrapped_app
        await app(scope, receive, sender)
    .venv\Lib\site-packages\fastapi\middleware\asyncexitstack.py:18: in __call__
        await self.app(scope, receive, send)
    .venv\Lib\site-packages\starlette\routing.py:683: in __call__
        await self.middleware_stack(scope, receive, send)
    .venv\Lib\site-packages\fastapi\routing.py:2965: in app
        await route.handle(scope, receive, send)
    .venv\Lib\site-packages\fastapi\routing.py:1381: in handle
        await super().handle(scope, receive, send)
    .venv\Lib\site-packages\starlette\routing.py:289: in handle
        await self.app(scope, receive, send)
    .venv\Lib\site-packages\fastapi\routing.py:179: in app
        await wrap_app_handling_exceptions(app, request)(scope, receive, send)
    .venv\Lib\site-packages\starlette\_exception_handler.py:53: in wrapped_app
        raise exc
    .venv\Lib\site-packages\starlette\_exception_handler.py:42: in wrapped_app
        await app(scope, receive, sender)
    .venv\Lib\site-packages\fastapi\routing.py:165: in app
        response = await f(request)
                ^^^^^^^^^^^^^^^^
    .venv\Lib\site-packages\fastapi\routing.py:769: in app
        raw_response = await run_endpoint_function(
    .venv\Lib\site-packages\fastapi\routing.py:390: in run_endpoint_function
        return await run_in_threadpool(
    .venv\Lib\site-packages\starlette\concurrency.py:34: in run_in_threadpool
        return await anyio.to_thread.run_sync(func)
            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    .venv\Lib\site-packages\anyio\to_thread.py:65: in run_sync
        return await get_async_backend().run_sync_in_worker_thread(
    .venv\Lib\site-packages\anyio\_backends\_asyncio.py:2779: in run_sync_in_worker_thread
        return await future
            ^^^^^^^^^^^^
    .venv\Lib\site-packages\anyio\_backends\_asyncio.py:1124: in run
        result = context.run(func, *args)
                ^^^^^^^^^^^^^^^^^^^^^^^^
    .venv\Lib\site-packages\fastapi\telemetry\_api.py:251: in _run_sync_endpoint
        return function(**arguments)
            ^^^^^^^^^^^^^^^^^^^^^
    _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

    req = RentalRequest(district='Есиль', rooms=1, area=33.1, floor=2, floors=16, year=1994, furniture='yes', dist_center=3.3, price=165000.0, photos=1)

        @app.post("/predict")
        def predict(req: RentalRequest):
    >       proba = ml["predictor"].predict(req.model_dump())
                    ^^^^^^^^^^^^^^^
    E       KeyError: 'predictor'

    app\main.py:35: KeyError
    ============================================================================================== warnings summary ===============================================================================================
    .venv\Lib\site-packages\fastapi\testclient.py:1
    C:\Users\User\Projects\VOT-Lab11\.venv\Lib\site-packages\fastapi\testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
        from starlette.testclient import TestClient as TestClient  # noqa

    -- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
    =========================================================================================== short test summary info ===========================================================================================
    FAILED tests/test_api.py::test_health - AssertionError: assert {'status': 'o...oaded': False} == {'status': 'ok'}
    FAILED tests/test_api.py::test_predict_ok - KeyError: 'predictor'
    2 failed, 1 passed, 1 warning in 0.88s
```

| Тест | Результат | Причина |
| :--- | :---: | :--- |
| test_health | FAILED | Изменена структура ответа |
| test_predict_ok | FAILED | Не выполнен lifespan |
| test_predict_invalid | PASSED | Валидация выполняется до модели |



### 5.11. Шаг 11. Результат в Git 
```console
PS C:\Users\User\Projects\vot-lab11> git log --oneline                              
    53ec3b9 (HEAD -> lab11-fastapi-service, origin/lab11-fastapi-service) ЛР11: загрузка
    297bb1a (tag: v0.11-api) ЛР11: загрузка модели через lifespan
    f5803e3 ЛР11: настройки Settings и .env
    b173c8b ЛР11: тесты API
    998bab9 ЛР11: проверка API через браузер
    8fd5b77 ЛР11: эндпоинт /predict
    67dd345 ЛР11: приложение FastAPI и /health
    796fbe1 ЛР11: схема входных данных
    aca124f ЛР11: схема входных данных
    0927fa7 ЛР11: знакомство с Pydantic
    0fc08fc ЛР11: зависимости сервиса
    f382e35 (origin/main, main) Стартовый проект
```
Итоговая версия проекта зафиксирована тегом `v0.11-api`


### 6.0  Контрольные вопросы 
#### 6.1. Зачем модели веб-сервис? Что происходит между отправкой JSON и получением прогноза?

1. Клиент отправляет POST-запрос с данными в формате JSON.
2. Uvicorn принимает HTTP-запрос.
3. FastAPI определяет соответствующий эндпоинт.
4. Pydantic выполняет валидацию входных данных.
5. Метод model_dump() преобразует объект в словарь.
6. RentalPredictor формирует DataFrame.
7. Random Forest вычисляет вероятность положительного класса.
8. FastAPI возвращает прогноз в формате JSON.
Так веб-сервис обеспечивает стандартизированный доступ к модели машинного обучения.

#### 6.2. Что означают коды 200, 404, 405 и 422? Какой запрос из шага 8 дал каждый из них?

| Код | Название | Причина | Пример запроса |
| ---: | :--- | :--- | :--- |
| 200 | OK | Успешная обработка | Корректный POST /predict |
| 404 | Not Found | Эндпоинт отсутствует | GET /unknown |
| 405 | Method Not Allowed | Метод не поддерживается | GET /predict |
| 422 | Unprocessable Entity | Некорректные входные данные | POST /predict с price=-1 |

HTTP-коды позволяют клиенту определить результат запроса и причину возможной ошибки.

#### 6.3. Почему в Pydantic тип — это приведение? Что станет со строками "165000" и "две" для поля с типом числа?

Pydantic в стандартном режиме выполняет проверку типов и автоматическое преобразование совместимых входных значений.

Например:

```python
price: float = Field(gt=0)
```

Строка `"165000"` будет преобразована в число `165000.0`.
Строка `"две"` не может быть преобразована в числовой тип, поэтому возникнет ValidationError.

Pydantic нормализует корректные значения и отклоняет некорректные.

#### 6.4. Зачем район описан через Literal, а не str? Почему year и furniture необязательны, а area — нет?

Тип Literal позволяет ограничить допустимые значения переменной конкретным набором значений.
Поля year и furniture являются необязательными, поскольку модель поддерживает обработку пропущенных значений.
Поле area является обязательным.


#### 6.5. Что вернула модель на словарь с опечаткой в шаге 2 и что ответит сервис на такой же запрос? Почему?

В ходе второго шага признак photos был ошибочно
заменён на photo.

Модель вернула прогноз 25,13%.

в DataFrame лишний признак photo игнорируется,отсутствующий photos заполняется пропущенным значением с последующей импутацией.

После внедрения Pydantic запрос будет отклонён с HTTP-кодом 422.

Причина в отсутствии обязательного поля photos в переданных данных.

#### 6.6. Зачем сервису эндпоинт /health? Почему он GET, а /predict — POST?

- Эндпоинт /health для проверки работоспособности веб-сервиса и наличия загруженной модели машинного обучения.
Метод GET используется для получения текущего состояния приложения без его изменения.

- Эндпоинт /predict принимает описание квартиры и выполняет прогнозирование.
Для передачи структурированных данных в формате JSON используется метод POST.

#### 6.7. Зачем путь к модели вынесен в .env? Для чего в Settings указан extra="ignore"?

Путь к модели вынесен в файл `.env`, чтобы при изменении местоположения модели не нужно было менять программный код.
Достаточно изменить путь в файле настроек.

`extra="ignore"` нужен, чтобы программа игнорировала лишние переменные в `.env` и не выдавала ошибку.

#### 6.8. Что выполняется до и после yield в lifespan? Почему тесты без with TestClient(app) перестали проходить?

- До `yield` загружается модель машинного обучения.
- Во время `yield` сервер работает и принимает запросы.
- После `yield` словарь с моделью очищается, и сервер завершает работу.
- Без `with TestClient(app)` функция lifespan не запускается, поэтому модель не загружается и тесты выдают ошибку.

#### 6.9. Зачем каждый шаг фиксируется коммитом и для чего нужен тег v0.11-api?

Коммиты фиксируют изменения кода и документации.

Это обеспечивает:
- отслеживание истории разработки;
- возможность восстановления предыдущих версий;
- анализ внесённых изменений;
- упрощение командной разработки.

Тег v0.11-api является постоянной меткой завершённой версии веб-сервиса.

Это позволяет идентифицировать версию проекта для дальнейшего развёртывания на сервере.
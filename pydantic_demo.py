from pydantic import BaseModel, Field, ValidationError

class Flat(BaseModel):
    district: str
    rooms: int = Field(ge=1)
    price: float = Field(gt=0)
    year: int | None = None


# 1. Корректные данные
f = Flat(district="Есиль", rooms="2", price="165000")

print(f)
print(f.model_dump())


# 2. Некорректные данные
try:
    Flat(district="Есиль", rooms="две", price=-1)

except ValidationError as e:
    print("Ошибок:", e.error_count())

    for err in e.errors():
        print(err["loc"], err["msg"])
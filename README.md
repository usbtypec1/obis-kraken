# obis-kraken

Решатель капчи Yii2 для OBIS (`obistest.manas.edu.kg`) на чистом Go.

```go
import "github.com/usbtypec1/obis-kraken/yiicaptcha"

solver, _ := yiicaptcha.New()
code, err := solver.SolvePNG(png, hash) // hash — из страницы или из ?refresh=1
```

- 100% решённых отложенных настоящих капч с учётом хеша (99.3% — ответ сети сразу совпал с хешем), ~2 мс на капчу.
- Только стандартная библиотека Go, без cgo; веса модели (378 КБ) встроены в бинарник.

**Документация:** [yiicaptcha/README.md](yiicaptcha/README.md): установка, API, пример входа в OBIS, версионирование, переобучение.

## Структура

| Путь | Что |
|---|---|
| `yiicaptcha/` | Go-пакет (библиотека) |
| `cmd/eval/` | Замер точности на `dataset/` |
| `synth/` | Генератор синтетических капч: оригинальный код Yii2 на PHP + GD в Docker |
| `train/` | Обучение (PyTorch), экспорт весов, псевдометки; `model_ft.pt` — текущий чекпоинт |
| `download_captchas.py` | Загрузка настоящих капч с хешами в `dataset/` |

Данные (`dataset/`, синтетика, `.npz`) в репозиторий не входят: их можно сгенерировать заново, см. раздел «Переобучение модели» в документации пакета.

## Версии

Теги `vX.Y.Z` по SemVer, изменения — в [CHANGELOG.md](CHANGELOG.md).

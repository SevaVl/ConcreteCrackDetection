# Окружение ConcreteCrackDetection

Текущее окружение использует Windows x64, Python 3.12.4 (64 бита) и pip 26.3. Интерпретатор проекта находится в `.venv/Scripts/python.exe`. PyTorch и Torchvision установлены в CPU-сборках.

Пошаговая установка, выбор интерпретатора VS Code, запуск, остановка и перенос локальных файлов описаны в [руководстве по установке](docs/INSTALLATION.md). В этом документе приведены закреплённые версии окружения.

| Библиотека | Установленная версия |
| --- | --- |
| PyTorch | `2.15.0+cpu` |
| Torchvision | `0.29.2+cpu` |
| Streamlit | `1.67.0` |
| OpenCV (`opencv-python`) | `5.1.0.95` |
| Pandas | `3.1.1` |
| Scikit-learn | `1.9.1` |
| Pillow | `13.0.0` |
| NumPy | `2.5.4` |
| Matplotlib | `3.11.2` |
| pytest | `9.2.0` |

## Восстановление в Windows

Выполняйте команды в PowerShell из корня проекта. Если `.venv` уже есть, используйте его и переходите к проверке окружения.

1. Установите 64-разрядный Python 3.12.4 с Windows Launcher. Проверьте версию и разрядность интерпретатора, который выбирает `py -3.12`. [Страница выпуска Python 3.12.4](https://www.python.org/downloads/release/python-3124/)

   ```powershell
   py -3.12 -B -c "import sys; assert sys.version_info[:3] == (3, 12, 4) and sys.maxsize > 2**32, sys.version; print(sys.version)"
   ```

2. Если `.venv` отсутствует, создайте его после успешной проверки Python.

   ```powershell
   py -3.12 -m venv .venv
   ```

3. Установите зависимости в новое окружение. В `requirements.txt` закреплены прямые зависимости и версия pytest, а также указан дополнительный индекс для CPU-сборок PyTorch и Torchvision. Версии транзитивных зависимостей определяет pip.

   ```powershell
   & '.venv/Scripts/python.exe' -m pip install -r requirements.txt
   ```

### Отдельная установка PyTorch и Torchvision для CPU

Команда устанавливает обе CPU-сборки из официального индекса PyTorch. Установка через `requirements.txt` уже включает эти пакеты. [Инструкции PyTorch](https://pytorch.org/get-started/previous-versions/)

```powershell
& '.venv/Scripts/python.exe' -m pip install 'torch==2.15.0+cpu' 'torchvision==0.29.2+cpu' --index-url https://download.pytorch.org/whl/cpu
```

## Проверка окружения

Убедитесь, что используется Python 3.12.4, `pip check` проходит без ошибок, библиотеки из списка импортируются и версии PyTorch и Torchvision имеют суффикс `+cpu`.

```powershell
& '.venv/Scripts/python.exe' --version
& '.venv/Scripts/python.exe' -B -m pip check
& '.venv/Scripts/python.exe' -B -c "import cv2, matplotlib, numpy, pandas, PIL, pytest, sklearn, streamlit, torch, torchvision; print(torch.__version__, torchvision.__version__); print(torch.tensor([1, 2]).sum().item())"
```

Последняя команда должна вывести `2.15.0+cpu 0.29.2+cpu` и `3`.

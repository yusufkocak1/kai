#!/bin/bash
# macOS: Finder'da çift tıkla. Python yoksa kurar, sonra veri → ön eğitim → SFT.
cd "$(dirname "$0")" || exit 1

find_python() {
  for c in python3.13 python3.12 python3.11 python3.10 python3 \
           /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 /opt/homebrew/bin/python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
      PY="$c"; return 0
    fi
  done
  return 1
}

if ! find_python; then
  echo "Python 3.10+ bulunamadı, kuruluyor..."
  if command -v brew >/dev/null 2>&1; then
    brew install python@3.12
  else
    PKG="/tmp/python-3.12.10-macos11.pkg"
    curl -fL -o "$PKG" "https://www.python.org/ftp/python/3.12.10/python-3.12.10-macos11.pkg" && open -W "$PKG"
  fi
  if ! find_python; then
    echo "Python kurulamadı. https://www.python.org/downloads/ adresinden kurup bu dosyayı tekrar aç."
    open "https://www.python.org/downloads/"
    read -r -p "Kapatmak için Enter'a bas"; exit 1
  fi
fi
echo "Python: $PY"

if [ ! -x .venv/bin/python ]; then
  echo "İlk çalıştırma: sanal ortam kuruluyor..."
  "$PY" -m venv .venv || { read -r -p "Sanal ortam kurulamadı. Enter"; exit 1; }
fi
echo "Gerekli paketler kontrol ediliyor..."
.venv/bin/python -m pip install -q --disable-pip-version-check -r requirements.txt || { read -r -p "Paketler kurulamadı. Enter"; exit 1; }
.venv/bin/python -c "import torch; print('Apple GPU (MPS):', 'var' if torch.backends.mps.is_available() else 'yok, CPU kullanılacak')"

caffeinate -i -w $$ &
TOKENS="${TOKENS:-600M}"
PRESET="${PRESET:-${PRESENT:-25m}}"
echo "Ayarlar: model $PRESET · veri $TOKENS token"
echo
echo "1) Türkçe veri hazırlanıyor: $TOKENS token"
.venv/bin/python pretrain/prepare.py --tokens "$TOKENS" --out data_tr || { read -r -p "Enter"; exit 1; }
echo
echo "2) Eğitim: $PRESET. Durdurmak için Ctrl+C, devam için bu dosyayı tekrar aç."
.venv/bin/python pretrain/train.py --preset "$PRESET" --data data_tr --out "runs/tr$PRESET" || { read -r -p "Enter"; exit 1; }
echo
echo "3) SFT: modele soru-cevap öğretiliyor."
.venv/bin/python pretrain/sft.py --base "runs/tr$PRESET" --out "runs/tr$PRESET-sft"
echo
echo "Sohbet: .venv/bin/python pretrain/sample.py --run runs/tr$PRESET-sft --chat"
read -r -p "Kapatmak için Enter'a bas"

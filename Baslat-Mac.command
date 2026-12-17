#!/bin/bash
# macOS: Finder'da çift tıkla. İlk seferde Python ve paketleri kurar, sonra kai'yi tarayıcıda açar.
cd "$(dirname "$0")" || exit 1

find_python() {
  for c in python3.12 python3.13 python3.11 python3.10 python3 \
           /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 /opt/homebrew/bin/python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" tools/python_ok.py >/dev/null 2>&1; then
      PY="$c"; return 0
    fi
  done
  return 1
}

if [ -x .venv/bin/python ] && ! .venv/bin/python tools/python_ok.py; then
  echo "Sanal ortam bozuk ya da uygun değil, yeniden kuruluyor..."
  rm -rf .venv
fi

if [ ! -x .venv/bin/python ]; then
  if ! find_python; then
    echo "Uygun Python (3.10-3.13) bulunamadı, Python 3.12 kuruluyor..."
    if command -v brew >/dev/null 2>&1; then
      brew install python@3.12
    else
      PKG="/tmp/python-3.12.10-macos11.pkg"
      curl -fL -o "$PKG" "https://www.python.org/ftp/python/3.12.10/python-3.12.10-macos11.pkg" && open -W "$PKG"
    fi
    if ! find_python; then
      echo "Python kurulamadı. Açılan sayfadan Python 3.12'yi kurup bu dosyayı tekrar aç."
      open "https://www.python.org/downloads/release/python-31210/"
      read -r -p "Kapatmak için Enter'a bas"; exit 1
    fi
  fi
  echo "İlk çalıştırma: sanal ortam kuruluyor ($PY)..."
  "$PY" -m venv .venv || { read -r -p "Sanal ortam kurulamadı. Enter"; exit 1; }
fi

echo "Gerekli paketler kontrol ediliyor. İlk seferde birkaç dakika sürebilir..."
if ! .venv/bin/python -m pip install -q --disable-pip-version-check --prefer-binary \
     --only-binary=safetensors,tokenizers,hf-xet,pyarrow,numpy -r requirements.txt; then
  echo
  echo "Paketler kurulamadı. Hatanın ayrıntısı yukarıda."
  read -r -p "Kapatmak için Enter'a bas"; exit 1
fi

echo "kai başlatılıyor. Tarayıcı kendiliğinden açılacak. Kapatmak için bu pencereyi kapat."
.venv/bin/python server.py --open
read -r -p "Kapatmak için Enter'a bas"

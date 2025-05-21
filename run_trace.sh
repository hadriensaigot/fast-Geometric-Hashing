#!/bin/bash

# Name der Ausgabedatei
OUTPUT=test
TRACE_FILE=test_output.trace

# 1. Kompilieren
echo "🔧 Kompiliere $OUTPUT..."
g++ -std=c++17 -O2 -mavx test_artificial_new_hash.cpp \
  -DOPT_LEVEL=3 \
  -I/usr/local/include/opencv4 -L/usr/local/lib \
  -lopencv_core -lopencv_imgproc -lopencv_highgui -lopencv_features2d \
  -lboost_serialization \
  -o $OUTPUT

if [ $? -ne 0 ]; then
  echo "❌ Kompilierung fehlgeschlagen."
  exit 1
fi

# 2. Alte Trace-Datei löschen (falls vorhanden)
rm -f "$TRACE_FILE"

# 3. Profiling starten
echo "📊 Starte Profiling..."
xcrun xctrace record \
  --template "Time Profiler" \
  --output "$TRACE_FILE" \
  --launch -- ./$OUTPUT offline

# 4. Öffne die Trace-Datei in Instruments
echo "📂 Öffne $TRACE_FILE in Instruments..."
open "$TRACE_FILE"


#Ausführbar mit chmod +x run_trace.sh
#Starteb mit ./run_trace.sh
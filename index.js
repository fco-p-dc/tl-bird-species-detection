// Clasificacion de aves en tiempo real usando un modelo ONNX y la webcam
async function app() {
  const webcamElement = document.getElementById('webcam');
  const outEl = document.getElementById('console');

  const MODEL_FILENAME = 'saved_birds_model.onnx';
  const LABELS_FILENAME = 'class_names.json';
  const TARGET_HEIGHT = 224;
  const TARGET_WIDTH = 224;

  // Checamos si ONNX Runtime esta cargado
  if (typeof ort === 'undefined') {
    outEl.innerText = 'ERROR: ONNX Runtime not loaded. Check ort.min.js';
    return;
  }

  outEl.innerText = 'Cargando modelo...';

  // Cargamos el modelo ONNX
  let session;
  try {
    session = await ort.InferenceSession.create(MODEL_FILENAME);
    console.log('✓ Modelo ONNX cargado exitosamente');
  } catch (e) {
    console.error('Failed to load ONNX model:', e);
    outEl.innerText = 'ERROR: Failed to load model. Check console and ensure saved_birds_model.onnx is in the same folder.';
    return;
  }

  // Obtenemos los nombres de entrada y salida del modelo
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  console.log(`Model input: ${inputName}, output: ${outputName}`);

  // Cargamos las etiquetas de clase
  let labels = null;
  try {
    const response = await fetch(LABELS_FILENAME);
    if (response.ok) {
      labels = await response.json();
      console.log(`✓ Loaded ${Object.keys(labels).length} class labels`);
    } else {
      console.warn('Could not load class_names.json');
    }
  } catch (e) {
    console.warn('Could not load class_names.json:', e);
  }

  // Inicializamos la webcam usando TensorFlow.js
  let webcam;
  try {
    // Ensure the video element will allow inline playback on mobile
    try {
      webcamElement.setAttribute('playsinline', '');
      webcamElement.playsInline = true;
    } catch (ignore) {}

    // Warn if page is not served from a secure origin — getUserMedia usually requires HTTPS or localhost
    const isLocalhost = location.hostname === 'localhost' || location.hostname === '127.0.0.1';
    if (location.protocol !== 'https:' && !isLocalhost) {
      console.warn('Insecure origin detected. getUserMedia may be blocked on mobile browsers. Serve the site over HTTPS or use localhost.');
      outEl.innerText = 'AVISO: La página no está en un origen seguro. Para que la cámara funcione en móvil, abre la página desde `https` o `localhost` (ver consola para más detalles).';
    }
    webcam = await tf.data.webcam(webcamElement, {
      resizeHeight: TARGET_HEIGHT,
      resizeWidth: TARGET_WIDTH,
      facingMode: 'environment'
    });
    console.log('✓ Webcam initialized');
  } catch (e) {
    console.error('Failed to initialize webcam:', e);
    outEl.innerText = 'ERROR: Could not access webcam. Please allow camera permissions.';
    return;
  }

  outEl.innerText = 'Modelo cargado! Iniciando predicciones...';

  let frameCount = 0;
  
  // Bucle principal de predicción
  while (true) {
    const img = await webcam.capture(); // [224, 224, 3]
    frameCount++;

    try {
      // Preprocesar imagen
      const inputTensor = tf.tidy(() => {
        let t = img.toFloat(); // [224, 224, 3] in range [0, 255]
        
        // Normalizamos a [0, 1] - el modelo hace el preprocesamiento de EfficientNet internamente
        //t = t.div(255.0);
        
        // Añadimos la dimensión de batch: [1, 224, 224, 3]
        t = t.expandDims(0);
        
        return t;
      });

      // Convertir a array regular para ONNX
      const inputData = await inputTensor.data();
      const dims = [1, TARGET_HEIGHT, TARGET_WIDTH, 3];

      // Crear tensor ONNX
      const ortTensor = new ort.Tensor('float32', inputData, dims);

      // Ejecutar inferencia
      const feeds = {};
      feeds[inputName] = ortTensor;
      const results = await session.run(feeds);

      // Obtener probabilidades de salida
      const outputTensor = results[outputName];
      const probabilities = outputTensor.data;

      // Encontrar las 5 mejores predicciones
      const indices = Array.from(probabilities.keys());
      indices.sort((a, b) => probabilities[b] - probabilities[a]);
      const top5Indices = indices.slice(0, 5);

      // Formatear resultados
      const topPrediction = top5Indices[0];
      const topProb = probabilities[topPrediction];
      const topLabel = labels ? labels[topPrediction] : `Class ${topPrediction}`;

      // Construir texto para mostrar
      let displayText = `Predicción: ${topLabel}\n`;
      displayText += `Confianza: ${(topProb * 100).toFixed(2)}%\n\n`;
      displayText += 'Top 5:\n';
      
      top5Indices.forEach((idx, rank) => {
        const label = labels ? labels[idx] : `Class ${idx}`;
        const prob = probabilities[idx];
        displayText += `${rank + 1}. ${label}: ${(prob * 100).toFixed(2)}%\n`;
      });

      outEl.innerText = displayText;

      // Registrar estadísticas cada 30 frames
      if (frameCount % 30 === 0) {
        const stats = getArrayStats(inputData);
        console.log(`Frame ${frameCount} - Input stats:`, stats);
        
        const outputStats = getArrayStats(probabilities);
        console.log(`Frame ${frameCount} - Output stats:`, outputStats);
      }

      // Limpiar
      tf.dispose(inputTensor);

    } catch (err) {
      console.error('Prediction error:', err);
      outEl.innerText = 'ERROR: Prediction failed. See console.';
    } finally {
      img.dispose();
    }

    // Esperar al siguiente frame
    await tf.nextFrame();
  }
}

// Función auxiliar para obtener estadísticas de un array
function getArrayStats(arr) {
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;

  for (let i = 0; i < arr.length; i++) {
    const val = arr[i];
    if (val < min) min = val;
    if (val > max) max = val;
    sum += val;
  }

  const mean = sum / arr.length;

  return {
    min: min.toFixed(6),
    max: max.toFixed(6),
    mean: mean.toFixed(6),
    length: arr.length
  };
}

// Iniciar la aplicación
app().catch(err => {
  console.error('Error de la aplicación:', err);
  document.getElementById('console').innerText = 'ERROR FATAL: ' + err.message;
});
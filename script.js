let model;
let webcam;
let maxPredictions;

// Carregar o modelo
async function init() {
    const URL = './tm-my-image-model/';
    const modelURL = URL + 'model.json';
    const metadataURL = URL + 'metadata.json';

    model = await tmImage.load(modelURL, metadataURL);
    maxPredictions = model.getTotalClasses();

    document.getElementById('result').innerText = 'Modelo carregado. Escolha uma imagem ou use a webcam.';
}

// Iniciar webcam
async function startWebcam() {
    try {
        // Testar acesso à câmera primeiro
        const stream = await navigator.mediaDevices.getUserMedia({ video: true });
        console.log('Câmera acessada com sucesso');
        stream.getTracks().forEach(track => track.stop()); // Parar o teste

        webcam = new tmImage.Webcam(200, 200, true);
        await webcam.setup();
        await webcam.play();
        document.getElementById('webcam').style.display = 'block';
        document.getElementById('webcam').srcObject = webcam.webcam.srcObject;
        document.querySelector('.media-section').classList.add('active');
        document.getElementById('capture-btn').style.display = 'block';
        document.getElementById('uploaded-image').style.display = 'none'; // Ocultar imagem carregada
        document.getElementById('canvas').style.display = 'none'; // Ocultar canvas capturado
        // Remover intervalo anterior se existir
        if (window.predictionInterval) clearInterval(window.predictionInterval);
        // Iniciar predição em tempo real
        window.predictionInterval = setInterval(predictWebcam, 500);
    } catch (error) {
        console.error('Erro ao iniciar webcam:', error);
        document.getElementById('result').innerText = 'Erro ao acessar webcam. Verifique permissões e se a câmera não está em uso.';
        alert('Erro ao acessar webcam: ' + error.message);
    }
}

// Predizer webcam em tempo real
async function predictWebcam() {
    if (webcam) {
        try {
            webcam.update();
            const prediction = await model.predict(webcam.canvas);
            let maxProb = 0;
            let bestClass = '';
            for (let i = 0; i < maxPredictions; i++) {
                if (prediction[i].probability > maxProb) {
                    maxProb = prediction[i].probability;
                    bestClass = prediction[i].className;
                }
            }
            if (maxProb > 0.5) {
                document.getElementById('result').innerHTML = bestClass;
            } else {
                document.getElementById('result').innerHTML = 'Comida não reconhecida.';
            }
        } catch (error) {
            console.error('Erro na predição em tempo real:', error);
        }
    }
}

// Capturar imagem da webcam
async function captureImage() {
    if (webcam) {
        const canvas = document.getElementById('canvas');
        const context = canvas.getContext('2d');
        canvas.width = webcam.webcam.videoWidth;
        canvas.height = webcam.webcam.videoHeight;
        context.drawImage(webcam.webcam, 0, 0);
        canvas.style.display = 'block';
        document.getElementById('webcam').style.display = 'none';
        document.getElementById('capture-btn').style.display = 'none';
        if (window.predictionInterval) {
            clearInterval(window.predictionInterval);
            window.predictionInterval = null;
        }
        await predictCaptured();
        webcam.stop(); // Parar webcam
    }
}

// Predizer imagem capturada
async function predictCaptured() {
    const canvas = document.getElementById('canvas');
    const prediction = await model.predict(canvas);
    let maxProb = 0;
    let bestClass = '';
    for (let i = 0; i < maxPredictions; i++) {
        if (prediction[i].probability > maxProb) {
            maxProb = prediction[i].probability;
            bestClass = prediction[i].className;
        }
    }
    if (maxProb > 0.5) {
        document.getElementById('result').innerHTML = bestClass;
    } else {
        document.getElementById('result').innerHTML = 'Comida não reconhecida.';
    }
}

// Predizer imagem carregada
async function predictImage() {
    const image = document.getElementById('uploaded-image');
    const prediction = await model.predict(image);
    let maxProb = 0;
    let bestClass = '';
    for (let i = 0; i < maxPredictions; i++) {
        if (prediction[i].probability > maxProb) {
            maxProb = prediction[i].probability;
            bestClass = prediction[i].className;
        }
    }
    if (maxProb > 0.5) {
        document.getElementById('result').innerHTML = bestClass;
    } else {
        document.getElementById('result').innerHTML = 'Comida não reconhecida.';
    }
}

// Event listeners
document.getElementById('webcam-btn').addEventListener('click', startWebcam);
document.getElementById('capture-btn').addEventListener('click', captureImage);

document.getElementById('image-upload').addEventListener('change', (event) => {
    const file = event.target.files[0];
    if (file) {
        const reader = new FileReader();
        reader.onload = (e) => {
            const img = document.getElementById('uploaded-image');
            img.src = e.target.result;
            img.style.display = 'block';
            document.getElementById('webcam').style.display = 'none';
            document.getElementById('canvas').style.display = 'none';
            document.getElementById('capture-btn').style.display = 'none';
            document.querySelector('.media-section').classList.add('active');
            img.onload = predictImage;
        };
        reader.readAsDataURL(file);
    }
});

// Inicializar
init();
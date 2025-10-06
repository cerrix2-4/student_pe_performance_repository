const form = document.getElementById('predictionForm');
const resultDiv = document.getElementById('result');

form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const formData = new FormData(form);
    const payload = {};
    formData.forEach((value, key) => {
        if (value !== "" && !isNaN(value)) {
            payload[key] = parseFloat(value);
        } else {
            payload[key] = value;
        }
    });

    try {
        const resp = await fetch("/predict", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify(payload)
        });
        const data = await resp.json();

        if (data.error) {
            resultDiv.innerHTML = `<h3>Errore</h3><p>${data.error}</p>`;
        } else {
            let html = `<h3>Predizione:</h3><p><strong>${data.prediction}</strong></p>`;
            html += `<h3>Probabilità:</h3><ul>`;
            for (const [cls, prob] of Object.entries(data.probabilities)) {
                html += `<li>${cls}: ${(prob*100).toFixed(2)}%</li>`;
            }
            html += `</ul>`;
            resultDiv.innerHTML = html;
        }
    } catch (err) {
        resultDiv.innerHTML = `<h3>Errore nella chiamata:</h3><p>${err}</p>`;
    }
});

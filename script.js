const API_URL = "http://localhost:5000/predict";

function uploadImage() {
    const fileInput = document.getElementById("fileInput");
    const file = fileInput.files[0];

    if (!file) {
        alert("Please select an image!");
        return;
    }

    // Preview Image
    const preview = document.getElementById("preview");
    preview.innerHTML = `<img src="${URL.createObjectURL(file)}">`;

    const formData = new FormData();
    formData.append("file", file);

    fetch(API_URL, {
        method: "POST",
        body: formData
    })
    .then(res => res.json())
    .then(data => {
        document.getElementById("result").classList.remove("hidden");

        document.getElementById("label").innerText = `Result: ${data.label}`;
        document.getElementById("confidence").innerText =
            `Confidence: ${data.confidence}% (${data.conf_level})`;

        document.getElementById("split").innerText =
            `Dog: ${data.dog_pct}% | Cat: ${data.cat_pct}%`;

        // Top 5 predictions
        const top5List = document.getElementById("top5");
        top5List.innerHTML = "";

        data.top5.forEach(item => {
            const li = document.createElement("li");
            li.innerText = `${item.rank}. ${item.class} - ${item.score}%`;
            top5List.appendChild(li);
        });
    })
    .catch(err => {
        alert("Error: " + err);
    });
}
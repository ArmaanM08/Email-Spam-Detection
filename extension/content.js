let lastEmailText = "";

async function detectSpam() {
    const body = document.querySelector(".a3s");
    if (!body) return;

    const text = body.innerText?.trim();
    if (!text) return;

    // Prevent re-scanning the same email
    if (text === lastEmailText) return;
    lastEmailText = text;

    try {
        const response = await fetch("http://127.0.0.1:8000/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                subject: "",
                message: text
            })
        });

        if (!response.ok) {
            console.error("API error:", response.status);
            return;
        }

        const result = await response.json();
        showBanner(result);

    } catch (error) {
        console.error("Fetch error:", error);
    }
}

function showBanner(result) {
    const existing = document.getElementById("spam-detector-banner");
    if (existing) existing.remove();

    const div = document.createElement("div");
    div.id = "spam-detector-banner";

    const probability = result.spam_probability || 0;
    const isSpam = result.prediction === "spam";

    div.style.position = "fixed";
    div.style.top = "20px";
    div.style.right = "20px";
    div.style.padding = "14px 18px";
    div.style.zIndex = "9999";
    div.style.borderRadius = "12px";
    div.style.fontSize = "14px";
    div.style.fontWeight = "600";
    div.style.boxShadow = "0 8px 20px rgba(0,0,0,0.25)";
    div.style.backdropFilter = "blur(10px)";
    div.style.transition = "all 0.3s ease";

    if (isSpam) {
        div.style.background = "linear-gradient(135deg, #ef4444, #dc2626)";
        div.innerText = `‼️ Spam (${probability.toFixed(2)}%)`;
    } else {
        div.style.background = "linear-gradient(135deg, #22c55e, #16a34a)";
        div.innerText = `✅ Safe (${probability.toFixed(2)}%)`;
    }

    document.body.appendChild(div);
}

// 🔥 Observe Gmail dynamic changes
const observer = new MutationObserver(() => {
    detectSpam();
});

observer.observe(document.body, {
    childList: true,
    subtree: true
});
const form = document.getElementById("predictionForm");
const predictButton = document.getElementById("predictButton");
const resultValue = document.getElementById("resultValue");
const resultMessage = document.getElementById("resultMessage");

form.addEventListener("submit", async function (event) {
    event.preventDefault();

    predictButton.disabled = true;
    predictButton.textContent = "Predicting...";
    resultMessage.textContent = "Processing your input...";

    try {
        const dateValue = document.getElementById("date").value;
        const timeValue = document.getElementById("time").value;

        if (!dateValue || !timeValue) {
            throw new Error("Please select both date and time.");
        }

        const [year, month, day] = dateValue.split("-").map(Number);
        const [hour, minute] = timeValue.split(":").map(Number);

        // Construct date in local time to match the training features.
        const selectedDate = new Date(year, month - 1, day);
        const dayOfWeek = (selectedDate.getDay() + 6) % 7;

        const dayOfYear = Math.floor(
            (Date.UTC(year, month - 1, day) - Date.UTC(year, 0, 0))
            / 86400000
        );

        // Exact cyclical feature formulas from feature_engineering.py.
        const isWeekend = dayOfWeek >= 5 ? 1 : 0;
        const isRushHour =
            ((hour >= 7 && hour <= 9) ||
             (hour >= 16 && hour <= 18)) ? 1 : 0;

        const inputData = {
            holiday: document.getElementById("holiday").value,
            temp: Number(document.getElementById("temp").value),
            rain_1h: Number(document.getElementById("rain").value),
            snow_1h: Number(document.getElementById("snow").value),
            clouds_all: Number(document.getElementById("clouds").value),
            weather_main: document.getElementById("weather").value,

            hour: hour,
            day: day,
            day_of_week: dayOfWeek,
            month: month,
            year: year,
            day_of_year: dayOfYear,

            is_weekend: isWeekend,
            is_rush_hour: isRushHour,

            hour_sin: Math.sin(2 * Math.PI * hour / 24),
            hour_cos: Math.cos(2 * Math.PI * hour / 24),

            day_sin: Math.sin(2 * Math.PI * dayOfWeek / 7),
            day_cos: Math.cos(2 * Math.PI * dayOfWeek / 7),

            month_sin: Math.sin(2 * Math.PI * month / 12),
            month_cos: Math.cos(2 * Math.PI * month / 12)
        };

        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(inputData)
        });

        const result = await response.json();

        if (!response.ok || !result.success) {
            throw new Error(result.error || "Prediction failed.");
        }

        const prediction = result.predicted_traffic_volume;

        resultValue.textContent = Math.round(prediction).toLocaleString("en-IN");
        resultMessage.textContent =
            "Prediction completed successfully for the selected conditions.";

    } catch (error) {
        resultValue.textContent = "Error";
        resultMessage.textContent = error.message;
    } finally {
        predictButton.disabled = false;
        predictButton.textContent = "Predict Traffic Volume";
    }
});

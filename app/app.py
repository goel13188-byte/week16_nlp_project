import gradio as gr
from inference import predict_with_threshold, simple_explanation

def app_predict(text):
    label, confidence, details = predict_with_threshold(text)
    explanation = simple_explanation(text)

    return {
        "Label": label,
        "Confidence": round(confidence, 3),
        "Details": details,
        "Explanation": explanation
    }

demo = gr.Interface(
    fn=app_predict,
    inputs=gr.Textbox(lines=4, placeholder="Enter text here"),
    outputs="json",
    title="Offline Sentiment Analysis App",
    description="Rule-based NLP system (No ML, No Internet, No JSON)"
)

demo.launch()

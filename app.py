import gradio as gr
from flask import  Flask, app, request, jsonify
from gradio_client import Client, handle_file
import tempfile
import os

app = Flask(__name__)

# Initialize the Gradio client (model from Hugging Face Spaces)
client = Client("HudaHajira/glow-ai")

@app.route('/')
def index():
    return "Hello world"


@app.route('/predict_skin_type', methods=['POST'])
def predict_skin_type():
    try:
      
        image_file = request.files['image']

        # Save image temporarily
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            image_path = tmp.name
            image_file.save(image_path)

        # Get question responses from JSON body
        data = request.form
        q1 = data.get('q1')
        q2 = data.get('q2')
        q3 = data.get('q3')
        q4 = data.get('q4')
        q5 = data.get('q5')
        q6 = data.get('q6')
        q7 = data.get('q7')

        # Call the Gradio model
        result = client.predict(
            img=handle_file(image_path),
            q1=q1,
            q2=q2,
            q3=q3,
            q4=q4,
            q5=q5,
            q6=q6,
            q7=q7,
            api_name="/predict_skin_type"
        )

        os.remove(image_path)  # Clean up temp file

        skin_type = result[0]
        suggestion = result[1]

        return jsonify({
            "skin_type": skin_type,
            "suggestion": suggestion
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500
    
@app.route('/test_predict', methods=['GET'])
def test_predict():
    try:
        # Hardcoded image path (make sure the image exists locally)
        image_path = "img.jpeg"  # <-- Put a test image in same folder

        # Hardcoded values for testing
        q1 = "a"
        q2 = "yes"
        q3 = "no"
        q4 = "sometimes"
        q5 = "no"
        q6 = "yes"
        q7 = "no"

        # Call the Gradio model
        result = client.predict(
            img=handle_file(image_path),
            q1=q1,
            q2=q2,
            q3=q3,
            q4=q4,
            q5=q5,
            q6=q6,
            q7=q7,
            api_name="/predict_skin_type"
        )

        skin_type = result[0]
        suggestion = result[1]

        return jsonify({
            "skin_type": skin_type,
            "suggestion": suggestion
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
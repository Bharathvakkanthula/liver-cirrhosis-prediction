import joblib
import gradio as gr

loaded_model = joblib.load('model.pkl')
new_data = [[0,21464,1,1,1,1,1,14.5,261,2.60,156.0,1718.0,137.95,172.0,190.0,12.2]]
def predict(name,drug,age,gender,ascites,hepatomegaly,spiders,edema,bilirubin,cholesterol,albumin,copper,alk_phos,sgot,trygli,platelets,status):
    predicted_class = loaded_model.predict([[
        int(drug),
        int(age),
        int(gender),
        int(ascites),
        int(hepatomegaly),
        int(spiders),
        int(edema),
        float(bilirubin),
        float(cholesterol),
        float(albumin),
        float(copper),
        float(alk_phos),
        float(sgot),
        float(trygli),
        float(platelets),
        float(status)
    ]])
    return predicted_class[0]

with gr.Blocks() as demo:
    name = gr.Textbox(label='Name')
    drug = gr.Textbox(label='Drug')
    age = gr.Textbox(label="Age")
    gender = gr.Textbox(label="Gender")
    ascites = gr.Textbox(label="Ascites")
    hepatomegaly = gr.Textbox(label="Hepatomegaly")
    spiders = gr.Textbox(label="Spiders")
    edema = gr.Textbox(label = "Edema")
    bilirubin = gr.Textbox(label = "Bilirubin")
    cholesterol = gr.Textbox(label = "Cholestrol")
    albumin = gr.Textbox(label = "Albumin")
    copper = gr.Textbox(label = 'Copper')
    alk_phos = gr.Textbox(label = 'Alk_phos')
    sgot = gr.Textbox(label = 'SGOT')
    trygli = gr.Textbox(label = 'Tryglicerides')
    platelets = gr.Textbox(label = 'Platelets')
    status = gr.Textbox(label = "Status")
    
    output = gr.Textbox(label="Predicted Result")
    title="Liver Disease Prediction",

    predict_btn = gr.Button("Predict")
    predict_btn.click(
        fn=predict,
        inputs=[
            name,
            drug,
            age,
            gender,
            ascites,
            hepatomegaly,
            spiders,
            edema,
            bilirubin,
            cholesterol,
            albumin,
            copper,
            alk_phos,
            sgot,
            trygli,
            platelets,
            status
        ],
        outputs=output,
        api_name="predict",)

demo.launch()

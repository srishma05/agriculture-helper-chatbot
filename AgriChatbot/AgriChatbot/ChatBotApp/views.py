from django.shortcuts import render
from django.template import RequestContext
from django.contrib import messages
from django.http import HttpResponse
from django.core.files.storage import FileSystemStorage
import os
import cv2
import numpy as np
from numpy import dot
from numpy.linalg import norm
from sklearn.feature_extraction.text import TfidfVectorizer
import re
from django.views.decorators.csrf import csrf_exempt
import os
import speech_recognition as sr
import pandas as pd
import subprocess
from keras.models import model_from_json

plants = ['Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
          'Corn_(maize)___Common_rust_', 'Corn_(maize)___healthy', 'Corn_(maize)___Northern_Leaf_Blight', 'Grape___Black_rot', 'Grape___Esca_(Black_Measles)',
          'Grape___healthy', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Potato___Early_blight', 'Potato___healthy', 'Potato___Late_blight',
          'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___healthy', 'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot',
          'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot', 'Tomato___Tomato_mosaic_virus', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus']

recognizer = sr.Recognizer()

question = []
answer = []
global counter
counter = 0

dataset = pd.read_csv("Messages/diseases.txt", encoding='iso-8859-1',header=None)
dataset = dataset.values
for i in range(len(dataset)):
    disease = dataset[i,0]
    remedy = dataset[i,1]
    question.append(disease.strip().lower())
    answer.append(remedy)

dataset = pd.read_csv("Messages/chatbot.csv",encoding='iso-8859-1')
dataset = dataset.values
for i in range(len(dataset)):
    crop = dataset[i,0]
    rainfall = str(dataset[i,1])
    soil = str(dataset[i,2])
    irrigation = str(dataset[i,3])
    question.append(crop.strip().lower())
    answer.append(rainfall+" "+soil+" "+irrigation)

tfidf_vectorizer = TfidfVectorizer(use_idf=True, smooth_idf=False, norm=None, decode_error='replace')
tfidf = tfidf_vectorizer.fit_transform(question).toarray()

def getCount(X,Y):
    count = 0.0
    for i in range(len(X)):
        if X[i] > 0 and Y[i] > 0:
            count = count + 1
    if count > 0:
        count = float(count) / float(len(X))
    return count    


def Upload(request):
    if request.method == 'GET':
       return render(request, 'Upload.html', {})

def index(request):
    if request.method == 'GET':
       return render(request, 'index.html', {})

def Record(request):
    if request.method == 'GET':
       return render(request, 'Record.html', {})

@csrf_exempt
def record(request):
    if request.method == "POST":
        global answer, question, tfidf, tfidf_vectorizer, recognizer
        print("Enter")

        audio_data = request.FILES.get('data')
        fs = FileSystemStorage()

        # Remove old files if they exist
        if os.path.exists('ChatbotApp/static/record.wav'):
            os.remove('ChatbotApp/static/record.wav')
        if os.path.exists('ChatbotApp/static/record1.wav'):
            os.remove('ChatbotApp/static/record1.wav')

        # Save new recorded audio
        fs.save('ChatbotApp/static/record.wav', audio_data)

        # Correct absolute paths (IMPORTANT)
        base_path = r"C:\Users\rajes\OneDrive\Desktop\22. Agri Chatbot\AgriChatbot\AgriChatbot\AgriChatbot\ChatBotApp\static\\"
        ffmpeg_path = r"C:\Users\rajes\OneDrive\Desktop\22. Agri Chatbot\AgriChatbot\AgriChatbot\AgriChatbot\ChatBotApp\static\ffmpeg.exe"

        # Convert audio using ffmpeg
        subprocess.run(
            [
                ffmpeg_path,
                "-y",
                "-i",
                base_path + "record.wav",
                base_path + "record1.wav"
            ],
            check=True
        )

        # Speech recognition
        with sr.WavFile('ChatbotApp/static/record1.wav') as source:
            audio = recognizer.record(source)

        try:
            text = recognizer.recognize_google(audio)
        except Exception:
            text = "unable to recognize"

        output = "unable to recognize"
        max_accuracy = 0
        index = -1
        recommend = []

        if text != "unable to recognize":
            query = text.strip().lower()
            testData = tfidf_vectorizer.transform([query]).toarray()[0]

            for i in range(len(tfidf)):
                predict_score = dot(tfidf[i], testData) / (norm(tfidf[i]) * norm(testData))
                if predict_score > max_accuracy:
                    max_accuracy = predict_score
                    index = i
                    recommend.append(i)

        if index != -1:
            output = answer[index] + "#"
            for i in range(len(recommend)):
                if recommend[i] != index:
                    output += question[recommend[i]]
                    break
        else:
            output = "Unable to recognize. Please Try Again"

        print(output)
        return HttpResponse("Chatbot: " + output, content_type="text/plain")     

def getChat(query):
    testArray = []
    testArray.append(query.strip().lower())
    testStory = tfidf_vectorizer.transform(testArray).toarray()
    similarity = 0
    user_story = "I am not trained to answer given question"
    testStory = testStory[0]
    for i in range(len(tfidf)):
        classify = dot(tfidf[i], testStory)/(norm(tfidf[i])*norm(testStory))
        count = getCount(tfidf[i],testStory)
        if classify > similarity:
            similarity = classify
            user_story = answer[i]
    return user_story

def ChatData(request):
    if request.method == 'GET':
        global counter
        query = request.GET.get('mytext', False)
        query = query.strip("\n").strip()
        output = getChat(query)
        if output == "I am not trained to answer given question":
            counter = counter + 1
        if counter >= 3:
            output = "Please ask related questions. Request you to get back on track"
            counter = 0
        return HttpResponse(output, content_type="text/plain")

def UploadAction(request):
    if request.method == 'POST':
        myfile = request.FILES['t1']
        fname = request.FILES['t1'].name
        fs = FileSystemStorage()
        if os.path.exists('ChatBotApp/static/plant/test.png'):
            os.remove('ChatBotApp/static/plant/test.png')
        filename = fs.save('ChatBotApp/static/plant/test.png', myfile)
        with open('model/model.json', "r") as json_file:
            loaded_model_json = json_file.read()
            classifier = model_from_json(loaded_model_json)
        json_file.close()
        classifier.load_weights("model/model_weights.h5")
        classifier._make_predict_function()

        img = cv2.imread('ChatBotApp/static/plant/test.png')
        img = cv2.resize(img, (64,64))
        im2arr = np.array(img)
        im2arr = im2arr.reshape(1,64,64,3)
        test = np.asarray(im2arr)
        test = test.astype('float32')
        test = test/255
        preds = classifier.predict(test)
        predict = np.argmax(preds)
        print(str(predict)+" "+plants[predict])
        img = cv2.imread('ChatBotApp/static/plant/test.png')
        img = cv2.resize(img,(650,450))
        chat_msg = getChat(plants[predict])
        cv2.putText(img, 'Crop Disease Predicted as '+plants[predict], (10, 25),  cv2.FONT_HERSHEY_SIMPLEX,0.7, (0, 255, 255), 2)
        cv2.imshow('Crop Disease Predicted as '+plants[predict],img)
        cv2.waitKey(0)
        context= {'data':"Crop Disease Predicted as "+plants[predict]+"<br/>Possible Remedy = "+chat_msg}
        return render(request, 'Chat.html', context) 
        






    


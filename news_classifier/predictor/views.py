from django.shortcuts import render
import joblib
import os

from django.conf import settings

model_path = os.path.join(settings.BASE_DIR, 'predictor', 'ml_models', 'news_model.pkl')
vectorizer_path = os.path.join(settings.BASE_DIR, 'predictor', 'ml_models', 'tfidf_vectorizer.pkl')
# Create your views here.


model=joblib.load(model_path)
vectorizer=joblib.load(vectorizer_path)




def predict_news(request):
    prediction=None
    if request.method=='POST':
        new_title=request.POST.get('headline')
        new_title_tfidf=vectorizer.transform([new_title])
        prediction=model.predict(new_title_tfidf)[0]
    return render(request, 'predict.html', {'prediction': prediction})
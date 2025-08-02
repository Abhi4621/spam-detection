import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import streamlit as st

try:
    data = pd.read_csv(r"C:/Users/RAJEE/OneDrive/Desktop/spam detection/spam.csv", encoding='latin1')
except FileNotFoundError:
    st.error("Error: 'spam.csv' not found. Please ensure the file path in the script is correct.")
    st.stop()

data = data.loc[:, ~data.columns.str.contains('^Unnamed')]
data.rename(columns={'v1': 'Category', 'v2': 'Message'}, inplace=True)
data.drop_duplicates(inplace=True)
data['Category'] = data['Category'].replace(['ham', 'spam'], ['Not Spam', 'Spam'])

mess = data['Message']
cat = data['Category']

mess_train, mess_test, cat_train, cat_test = train_test_split(mess, cat, test_size=0.2, random_state=42)

cv = CountVectorizer(stop_words='english')
features_train = cv.fit_transform(mess_train)

model = MultinomialNB()
model.fit(features_train, cat_train)

def predict(message):
    input_features = cv.transform([message])
    prediction = model.predict(input_features)
    return prediction[0]

st.header('Spam Detection')
input_mess = st.text_input('Enter Message Here')

if st.button('Validate'):
    if input_mess:
        output = predict(input_mess)
        st.markdown(f"**Result:** The message is likely **{output}**")
    else:
        st.warning("Please enter a message before validating.")
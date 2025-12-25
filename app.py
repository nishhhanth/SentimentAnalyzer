# Use a pipeline as a high-level helper
import gradio as gr
import matplotlib.pyplot as plt
from transformers import pipeline
import pandas as pd


# model_path="../Models/models--distilbert--distilbert-base-uncased-finetuned-sst-2-english/snapshots/714eb0fa89d2f80546fda750413ed43d93601a13"
analyzer = pipeline("text-classification", model="distilbert/distilbert-base-uncased-finetuned-sst-2-english")
# analyzer = pipeline("text-classification", model=model_path)
# print(analyzer(["This product was good", "This product was quite expensive"]))

def sentiment_analyzer(text):
    sentiment = analyzer(text)
    return sentiment[0]["label"]



def add_sentiment_to_excel(file_object):
    # Load file
    df = pd.read_excel(file_object)

    # Apply sentiment column
    df["Sentiment"] = df["Reviews"].apply(sentiment_analyzer)
    chart_object=sentiment_bar_chart(df)
    return df,chart_object

# result=add_sentiment_to_excel("../Files/dataset.xlsx")
# print(result)


def sentiment_bar_chart(df):
    sentiment_counts=df["Sentiment"].value_counts()
    fig, ax = plt.subplots()
    sentiment_counts.plot(kind="pie", ax=ax, autopct='%1.1f%%', color=['green', 'red'])
    ax.set_title("Review Sentiment Counts")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Count")
    #ax.set_xticklabels(['Positive', 'Negative'], rotation=0)
    return fig

gr.close_all()
demo=gr.Interface(fn=add_sentiment_to_excel,
                  inputs=[gr.File(label="Upload your review comment file")],
                  outputs=[gr.Dataframe(label="Sentiments"), gr.Plot(label="Sentiment Analysis")],
                  title="Sentiment Analyzer")
demo.launch()


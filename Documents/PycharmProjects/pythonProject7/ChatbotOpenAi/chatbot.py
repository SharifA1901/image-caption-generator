import nltk
import numpy as np
import json
import torch
import torch.nn as nn
from nltk_utils import bag_of_words, tokenize
from model import NeuralNet
from googlesearch import search
import spacy

# Load the SpaCy language model
nlp = spacy.load("en_core_web_sm")


def extract_entities(sentence):
    """
    Extract named entities from a sentence.
    """
    doc = nlp(sentence)
    return [(ent.text, ent.label_) for ent in doc.ents]


def analyze_sentence(sentence):
    """
    Perform a detailed analysis of the sentence.
    Returns entities and parts of speech tags.
    """
    doc = nlp(sentence)
    entities = [(ent.text, ent.label_) for ent in doc.ents]
    pos_tags = [(token.text, token.pos_) for token in doc]
    return entities, pos_tags


def autism_related_query(sentence):
    """
    Check if the sentence is related to autism.
    """
    autism_keywords = ["autism", "autistic", "ASD", "spectrum"]
    query_tokens = tokenize(sentence.lower())
    return any(token in autism_keywords for token in query_tokens)


def get_autism_info(entities, sentence):
    """
    Provide information about autism based on the sentence content.
    """
    if any(ent_type == "GPE" for ent_text, ent_type in entities) and "number" in sentence.lower():
        return "The number of autistic individuals can vary. Please refer to local health services or autism advocacy groups for specific statistics."
    return "I can provide information about autism. Could you please specify your question?"


def web_search(query, num_results=5):
    """
    Perform a web search using Google.
    """
    search_results = []
    for result in search(query, num_results=num_results):
        search_results.append(result)
    return search_results


# Load intents file
with open('intents.json', 'r') as f:
    intents = json.load(f)

# Load saved model data
data = torch.load('data.pth')
input_size = data['input_size']
hidden_size = data['hidden_size']
output_size = data['output_size']
all_words = data['all_words']
tags = data['tags']
model_state = data['model_state']

# Initialize the NeuralNet model and load saved parameters
model = NeuralNet(input_size, hidden_size, output_size)
model.load_state_dict(model_state)
model.eval()


def get_response(user_id, sentence):
    """
    Generate a response based on the user's input sentence.
    """
    entities, _ = analyze_sentence(sentence)

    student_name = next((ent_text for ent_text, ent_type in entities if ent_type == "PERSON"), None)
    if student_name:
        if "anxious" in sentence.lower() or "support" in sentence.lower():
            return f"To support {student_name}, consider creating structured environments, using clear communication, and engaging in activities that match their interests."

    sentence_tokens = tokenize(sentence)
    X = bag_of_words(sentence_tokens, all_words)
    X = X.reshape(1, X.shape[0])
    X = torch.from_numpy(X)
    output = model(X)
    _, predicted = torch.max(output, dim=1)
    tag = tags[predicted.item()]

    probs = torch.softmax(output, dim=1)
    prob = probs[0][predicted.item()]

    if prob.item() > 0.5:
        for intent in intents['intents']:
            if tag == intent['tag']:
                if tag == 'web_search_query':
                    return "\n".join(web_search(sentence, num_results=3))
                else:
                    return np.random.choice(intent['responses'])

    if autism_related_query(sentence):
        return get_autism_info(entities, sentence)

    return "I'm not sure how to respond to that. Can you rephrase or ask something else about autism?"


print("Let's chat! (type 'Thank you for your help, bye!' to exit)")
user_id = input("Enter your user ID: ")
while True:
    user_input = input("You: ")
    if user_input.lower() == 'thank you for your help, bye!':
        print("ChatBot: You're welcome! Goodbye!")
        break

    response = get_response(user_id, user_input)
    print("ChatBot:", response)

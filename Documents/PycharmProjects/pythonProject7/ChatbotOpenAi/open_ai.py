import os
import openai
openai.api_key = os.getenv("OPEN_API_KEY")
completion = openai.ChatCompletion.create(
    model="gpt-3.5-turbo",
    messages=[
        {"role": "user", "content": "Provide 5 test data in tabular format which includes Id, Name and City"}
    ]
)
print(completion.choices[0].message['content'])
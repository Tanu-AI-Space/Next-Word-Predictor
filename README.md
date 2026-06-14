# Next Word Prediction with LSTM

## Project Overview
This project implements a next word prediction model using a Long Short-Term Memory (LSTM) neural network. The model is trained on a text corpus to learn word sequences and predict the most probable next word given a sequence of preceding words. This type of model has applications in auto-completion, text generation, and conversational AI.

## Dataset
The model is trained on the **Sherlock Holmes Adventures** dataset, obtained from KaggleHub. This dataset consists of plain text stories, which are used to build the vocabulary and train the sequence prediction model.

### Data Source
`korpionn/next-word-prediction-dataset` from KaggleHub.

## Project Steps

### 1. Data Loading
The dataset is downloaded and loaded using `kagglehub`. The text file containing the stories is then read into a string.

### 2. Text Tokenization and Preprocessing
- **Tokenizer Initialization**: A `Tokenizer` from `tensorflow.keras.preprocessing.text` is used to convert text into numerical sequences.
- **Vocabulary Building**: The tokenizer is fitted on the entire text to build a vocabulary and assign unique integer IDs to each word.
- **Sequence Generation**: The text is split into sentences, and for each sentence, various `n`-gram sequences are generated. For example, from "The quick brown fox", sequences like "The quick", "The quick brown", and "The quick brown fox" are created.
- **Padding**: The generated sequences, which vary in length, are padded to a uniform maximum length (`max_len`) using `pad_sequences` with `padding='pre'`.
- **Feature and Label Split**: The padded sequences are split into input features (`X`) and target labels (`y`). `X` contains all but the last word of each sequence, and `y` contains the last word (the word to be predicted).
- **One-Hot Encoding**: The target labels `y` are converted into a one-hot encoded format suitable for multi-class classification, where the number of classes is equal to the vocabulary size.

### 3. Model Architecture
The model is a `Sequential` Keras model composed of the following layers:
- **Embedding Layer**: This layer converts word integer indices into dense vectors of fixed size (100 dimensions). `input_length` is set to `max_len-1` as this is the length of our input sequences `X`.
- **LSTM Layer**: A Long Short-Term Memory layer with 150 units, capable of learning long-term dependencies in the sequences.
- **Dense Output Layer**: A fully connected `Dense` layer with `8200` units (equal to the vocabulary size) and a `softmax` activation function to output a probability distribution over all possible next words.

### 4. Model Compilation and Training
- **Compilation**: The model is compiled with `loss='categorical_crossentropy'` (appropriate for one-hot encoded labels), `optimizer='adam'`, and `metrics=['accuracy']`.
- **Training**: The model is trained on the `X` and `y` data for 100 epochs. The training history provides insights into the model's performance over time.

### 5. Next Word Prediction
The `predict_next_word` function takes a `seed_text` and the number of words (`n_words`) to predict. It iteratively:
    1. Tokenizes and pads the `seed_text`.
    2. Uses the trained model to predict the probability distribution for the next word.
    3. Selects the word with the highest probability.
    4. Appends the predicted word to the `seed_text`.

## Usage

To use the next word prediction model:

1.  **Run all the cells in the notebook** to load the data, preprocess it, build, and train the model.
2.  Use the `predict_next_word(seed_text, n_words)` function with your desired starting text and the number of words you want to generate.

    ```python
    seed_text = "The game was"
    predicted_sentence = predict_next_word(seed_text, 5)
    print(predicted_sentence)
    # Expected output (may vary based on training):
    # 'The game was growing under it it had'
    ```

    ```python
    seed_text_2 = "Sherlock Holmes was a"
    predicted_sentence_2 = predict_next_word(seed_text_2, 4)
    print(predicted_sentence_2)
    # Expected output (may vary based on training):
    # 'Sherlock Holmes was a wife's quick baker and'
    ```

### Visualizing Prediction Probabilities
The `visualize_prediction_probabilities` function allows you to see the probability distribution of the top predicted next words for a given seed text.

```python
visualize_prediction_probabilities("The game was", top_n=10)
```

This will display a bar chart showing the top 10 most probable next words and their corresponding probabilities for the given seed text.

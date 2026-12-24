# 🧠 Artificial Neural Networks (ANN)

Understanding Neural Networks from the ground up — learning the concepts, exploring the mathematics, and implementing everything from scratch.

---

## 📚 Table of Contents

- [What is an ANN?](#-what-is-an-ann)
- [How Do We Simulate It?](#-how-do-we-simulate-it)
- [X — Input](#-x-input)
- [W — Weights](#-w-weights)
- [b — Bias](#-b-bias)
- [Activation Function](#-act-activation-function)
- [Limitations of the Current Model](#-limitations-of-the-current-model)
---

## 🧠 What is an ANN?

Before we start, what do you think about how humans think?

We receive information from our environment through our senses. Then, our brain processes that information, and based on that processing, we decide how to react or act.

So, think about this: if we want to give machines the ability to learn from information and make decisions, how can we do that?

Yes! We can simulate some aspects of this process using mathematics. We apply mathematical operations to data to discover patterns and relationships, then use what the machine has learned to make predictions or decisions.

And this is where **Neural Networks (NNs)** come in!

> 💡 **Note:** Artificial Neural Networks are inspired by biological neural networks, but they don't work exactly like the human brain.

![ANN VS Natural neural](img/Neural.png)

![Artificial Neural Network](img/ANN.png)

---

## 🔍 How Do We Simulate It?

We can think about the biological neuron and its artificial counterpart:

| Biological Neuron | Artificial Neuron |
|---|---|
| Dendrites | Input |
| Cell body (Soma) | Processes incoming signals (mathematical calculations) |
| Axon terminals | Pass the output to other neurons |

By taking inspiration from this structure, we can build an artificial neural network that learns patterns from data.

But is this enough?

Actually, no! If you look at the ANN figure, you can find four important terms:

- **X (Input)**
- **W (Weights)**
- **b (Bias)**

$$
z = \sum_{i=1}^{n} w_i x_i + b
$$

- **Act(z)**

$$
a = Act(z)
$$

But what do those terms mean?

---

## 📥 X — Input

So let's start with X!

To simplify things, think of `X` as the input features that we `feed` into a perceptron.

> **_What is Perceptron?_**
>
> A perceptron is a basic artificial neuron and one of the fundamental building blocks of an ANN.

### What is a Feature?

A `feature` is a `characteristic or property of the problem` that we want the machine to learn from.

For example, if we want to predict house prices, our features might be:

- `House size.`
- `Number of rooms.`
- `Number of bathrooms.`
- `Location.`

These are the characteristics that the machine will use to discover patterns and relationships with house prices.

First, we need to provide the machine with data so it can learn from it by identifying patterns and relationships.

### Size of Input Data

Okay, we understand what input data is, but does it have a specific size?

Yes! We represent input data mathematically using vectors or matrices, depending on how many examples we process.

For example, when processing multiple examples, we can represent the input using a matrix with dimensions:

`n × m`

Where:

- `n` = Number of features.
- `m` = Number of examples (samples).

For example, if we have 3 features and 5 examples:

$$
X \in \mathbb{R}^{3 \times 5}
$$

We can check its dimensions using:

```python
X.shape
```

> **Important:** In our current perceptron implementation, we start with a single input vector of shape `(n, 1)`. Later, we'll consider processing multiple examples using a matrix.

---

## ⚖️ W — Weights

Okay, now we understand what `X` is and why we need it. But what about the second term, `W`? What does it represent, and why do we need it?

### What are Weights?

`Weights` are `learnable parameters` that determine how much each input feature contributes to the neuron's output.

Initially, we usually `initialize` them with `random values`. During training, the neural network updates these values to improve its predictions and learn useful patterns from the data.

**Weights can be:**

| Weight Value | Meaning |
|---|---|
| Positive | The corresponding input contributes positively to the weighted sum. |
| Negative | The corresponding input contributes negatively to the weighted sum. |
| Close to zero | The corresponding input has a small contribution to the weighted sum. |

So, we have answered two questions: what `weights` are and why we need them.

Now, is there a specific size for `weights`?

### Weights Size

Yes! The dimensions of the `weight` matrix depend on the number of `input features` and the `number of neurons` in the layer.

Let's understand this using `matrix multiplication`.

We have:

$$
X \in \mathbb{R}^{n \times m}
$$

And a layer containing `k` `neurons`, then:

$$
W \in \mathbb{R}^{k \times n}
$$

We calculate the `weighted` sum using:

$$
Z = WX + b
$$

For `matrix multiplication`, the number of `columns` in the first matrix must equal the number of `rows` in the second matrix.

Therefore:

```python
W.shape[1] == X.shape[0]
```

The resulting dimensions will be:

$$
(k \times n)(n \times m) = (k \times m)
$$

Here, `k` represents the number of neurons in the layer.

For our current `single-neuron` perceptron, we have `k = 1`, so the weight matrix has shape `(1, n)` when using this matrix convention.

---

## ➕ b — Bias

Okay, okay! I understand `X` and `W`, but what about b?

Oh, this is the **Bias!**

### What is b?

**`Bias`** is a `learnable parameter` added to the weighted sum.

If we look at the equation:

$$
z = \sum_{i=1}^{n} w_i x_i + b
$$

We can think of `bias` as the `intercept in a linear equation`.

But why do we need it? And what happens if it `equals zero`?

### Why Do We Need b?

Let's look at the equation again:

$$
y = wx + b
$$

This is a linear equation.

**Without bias:**

$$
y = wx
$$

![Without bias](img/Without-b.png)

As you can see, `without bias`, the line always passes through the `origin (0, 0)`.

This `limits the position` of the line because we `cannot shift it up or down` independently of its slope.

**With bias:**

$$
y = wx + b
$$

![With bias](img/With-b.png)

Now, we can shift the line up or down by changing the `bias` without changing its slope.

This gives the model more `flexibility` when `learning patterns from data`.

---

## ⚡ Act — Activation Function

Okay, okay! Now I understand `X`, `W`, and `b`. But what about `Act`?

This is the `Activation Function`.

As we saw earlier, the weighted sum is a `linear operation`.

But what if the relationship we want to learn is `non-linear`?

For example, imagine a problem where the `relationship` between inputs and outputs cannot be represented by a straight line.

If we only use linear operations, `even stacking multiple layers won't help` us learn more complex `non-linear relationships`.

### Why?

Because `composing linear transformations still produces a linear transformation.`

So, we need something that introduces non-linearity into the network.

And this is the `role of activation functions!`

$$
a = Act(z)
$$

The `activation function` takes the weighted sum as input and transforms it into the neuron's output.

### Types of Activation Functions

We have several types of activation functions, such as:

![Activation Functions](img/Act-Function.png)

`We don't use all of them for every problem.` Instead, we choose a suitable activation function depending on the problem and the role of the layer.

For example:

- `ReLU`: Commonly used in hidden layers.
- `Sigmoid`: Commonly used for binary classification outputs.
- `Softmax`: Commonly used for multi-class classification outputs.
- `Linear`: Commonly used for regression outputs.

Each activation function has its own mathematical `behavior`, `advantages`, and `limitations`.
## 🚧 Limitations of the Current Model

Okay, we have built our first perceptron, and we understand how it receives input, calculates the weighted sum, and applies an activation function.

But is this model enough to solve every problem?

Let's find out by experimenting with a well-known dataset: **`XOR`**.

### 1. One Neuron Cannot Detect All Patterns

First, let's look at the `XOR` dataset:

|  X1 |  X2 | Output |
| --: | --: | -----: |
|   0 |   0 |      0 |
|   0 |   1 |      1 |
|   1 |   0 |      1 |
|   1 |   1 |      0 |

![XOR](img/XOR.png)

Now, let's try to use our current perceptron to separate these points.

As we know, our neuron calculates:

$$ z = w_1x_1 + w_2x_2 + b $$

Then, it applies the activation function to produce an output.

But here is the problem!

![Model work on XOR Problem](img/Model-represent-XOR.png)

Our single neuron can only create one straight decision boundary to separate the two classes. When we look at the `XOR` dataset, we find that one straight line cannot correctly separate all the points.

So, even if we change the weights and bias, we still cannot solve this problem using only one neuron.

### What Do We Need?

Think about it: what if we use more than one neuron?

Each neuron can detect a different pattern, and we can combine their outputs to detect more complex patterns.

So, we need to introduce more neurons and connect them together in layers. This leads us to **Multi-Layer Neural Networks**.

But remember, adding more neurons alone is not the whole solution. We also need non-linear activation functions so the network can learn non-linear patterns.

### 2. Our Model Does Not Learn Yet!

Okay, we have another problem.

As you can see in our implementation, the model initializes `weights` and `bias`, calculates the weighted sum, applies the activation function, and returns an output.

`But does this mean our machine has learned something?`

Actually, no!

Our model only performs mathematical calculations using the current `weights` and `bias`. It doesn't know whether its prediction is correct, and it doesn't try to improve its output.

So, how can we make our machine learn from data?

First, we need a way to measure how far the model's predictions are from the actual outputs. This is where the **Loss Function** comes in.

But measuring the error is not enough. We also need to know how to change the weights and bias to reduce that error.

To do that, we will need to introduce:

- **`Loss Function:`** Measures the difference between predictions and actual outputs.
- **`Backpropagation:`** Calculates how each parameter contributes to the loss.
- **`Optimization:`** Determines how to update the parameters using the calculated gradients.
- **`Parameter Update:`** Changes the weights and bias to help the model make better predictions.

Now, our model will not just calculate outputs. It will have a process to learn from data and improve its predictions.


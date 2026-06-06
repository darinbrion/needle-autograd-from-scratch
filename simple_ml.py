import struct
from typing import Union
import numpy as np
import gzip


def add(x: Union[float, np.ndarray], y: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """ A trivial 'add' function you should implement to get used to the
    autograder and submission system.  The solution to this problem is in the
    the homework notebook.

    Args:
        x (Python number or numpy array)
        y (Python number or numpy array)

    Return:
        Sum of x + y
    """
    return x + y

def parse_mnist(image_filename: str, label_filename: str) -> tuple[np.ndarray, np.ndarray]:
    """ Read an images and labels file in MNIST format.  See this page:
    http://yann.lecun.com/exdb/mnist/ for a description of the file format.

    Args:
        image_filename (str): name of gzipped images file in MNIST format
        label_filename (str): name of gzipped labels file in MNIST format

    Returns:
        Tuple (X,y):
            X (numpy.ndarray[np.float32]): 2D numpy array containing the loaded
                data.  The dimensionality of the data should be
                (num_examples x input_dim) where 'input_dim' is the full
                dimension of the data, e.g., since MNIST images are 28x28, it
                will be 784.  Values should be of type np.float32, and the data
                should be normalized to have a minimum value of 0.0 and a
                maximum value of 1.0 (i.e., scale original values of 0 to 0.0
                and 255 to 1.0).

            y (numpy.ndarray[dtype=np.uint8]): 1D numpy array containing the
                labels of the examples.  Values should be of type np.uint8 and
                for MNIST will contain the values 0-9.
    """
    with gzip.open(label_filename, "rb") as f:
      magic, num_items = struct.unpack(">II", f.read(8))
      y = np.frombuffer(f.read(num_items), dtype = np.uint8)

    with gzip.open(image_filename, "rb") as f:
      magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
      X = np.frombuffer(
        f.read(num_images * rows * cols), dtype = np.uint8
      ).reshape(num_images, rows * cols)
    
    X = X.astype(np.float32) / 255.0

    return X, y

def softmax_loss(Z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """ Return softmax loss.  Note that for the purposes of this assignment,
    you don't need to worry about "nicely" scaling the numerical properties
    of the log-sum-exp computation, but can just compute this directly.

    Args:
        Z (np.ndarray[np.float32]): 2D numpy array of shape
            (batch_size, num_classes), containing the logit predictions for
            each class.
        y (np.ndarray[np.uint8]): 1D numpy array of shape (batch_size, )
            containing the true label of each example.

    Returns:
        Average softmax loss over the sample. Shape=[] (aka scalar)
    """
    N = len(y)
    log_sum_exp = np.log(np.sum(np.exp(Z), axis=1))
    correct_logits = Z[np.arange(N), y]
    avg_loss = np.mean(log_sum_exp - correct_logits)
    return avg_loss

def softmax_regression_epoch(X: np.ndarray, y: np.ndarray, theta: np.ndarray, lr: float = 0.1, batch: int = 100):
    """ Run a single epoch of SGD for softmax regression on the data, using
    the step size lr and specified batch size.  This function should modify the
    theta matrix in place, and you should iterate through batches in X _without_
    randomizing the order.

    Args:
        X (np.ndarray[np.float32]): 2D input array of size
            (num_examples x input_dim).
        y (np.ndarray[np.uint8]): 1D class label array of size (num_examples,)
        theta (np.ndarrray[np.float32]): 2D array of softmax regression
            parameters, of shape (input_dim, num_classes)
        lr (float): step size (learning rate) for SGD
        batch (int): size of SGD minibatch

    Returns:
        None
    """
  
    k = theta.shape[1]
    num_updates = int(np.ceil(len(y) / batch))

    for i in range(num_updates):

      #1) creating mini batch
      a = batch * i
      b = batch * (i + 1)
      if b > len(y):
        b = len(y)

      X_mini_batch = X[a:b]
      y_mini_batch = y[a:b]

      #2) calculate gradient
      
      #calculating normalized Z 
      z_0 = np.exp(X_mini_batch @ theta)
      row_sums = z_0.sum(axis = 1, keepdims = True)
      Z = z_0 / row_sums #normalization applied row wise to get the matrix of logits

      #creating Iy
      identity = np.eye(k)
      I_y = identity[y_mini_batch]

      #calculate gradient formula
      m = len(X_mini_batch)
      grad = (1 / m) * X_mini_batch.T @ (Z - I_y)      

      #3) modify old theta in place using gd update rule   
      theta -= lr * grad

def nn_epoch(X: np.ndarray, y: np.ndarray, W1: np.ndarray, W2: np.ndarray, lr: float = 0.1, batch: int = 100):
    """ Run a single epoch of SGD for a two-layer neural network defined by the
    weights W1 and W2 (with no bias terms):
        logits = ReLU(X * W1) * W2
    The function should use the step size lr, and the specified batch size (and
    again, without randomizing the order of X).  It should modify the
    W1 and W2 matrices in place.

    Args:
        X (np.ndarray[np.float32]): 2D input array of size
            (num_examples x input_dim).
        y (np.ndarray[np.uint8]): 1D class label array of size (num_examples,)
        W1 (np.ndarray[np.float32]): 2D array of first layer weights, of shape
            (input_dim, hidden_dim)
        W2 (np.ndarray[np.float32]): 2D array of second layer weights, of shape
            (hidden_dim, num_classes)
        lr (float): step size (learning rate) for SGD
        batch (int): size of SGD minibatch

    Returns:
        None
    """
    #reminder: relu(x) = max(0,x)
    num_updates = int(np.ceil(len(y) / batch))

    for i in range(num_updates):
      
      #1) creating mini batch
      a = batch * i
      b = batch * (i + 1)
      if b > len(y):
        b = len(y)

      X_mini_batch = X[a:b]
      y_mini_batch = y[a:b]

      #2) Calculating gradients
      k = W2.shape[1]
      identity = np.eye(k) #creating Iy
      I_y = identity[y_mini_batch]


      Z1 = np.maximum(0, X_mini_batch @ W1)
      g2 = np.exp(Z1 @ W2)
      G2 = g2 / (g2.sum(axis = 1, keepdims = True)) - I_y
      G1 = (Z1 > 0) * (G2 @ W2.T)
      m = len(X_mini_batch)
      grad_W1 = (1/m) * X_mini_batch.T @ G1
      grad_W2 = (1/m) * Z1.T @ G2

      W1 -= lr * grad_W1
      W2 -= lr * grad_W2

### CODE BELOW IS FOR ILLUSTRATION, YOU DO NOT NEED TO EDIT

def loss_err(h: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ Helper function to compute both loss and error"""
    return softmax_loss(h,y), np.mean(h.argmax(axis=1) != y)


def train_softmax(X_tr: np.ndarray, y_tr: np.ndarray, X_te, y_te, epochs: int = 10, lr: float = 0.5, batch: int = 100,
                  cpp: bool = False, visualize_preds: bool = False) -> np.ndarray:
    """ Example function to fully train a softmax regression classifier """
    theta = np.zeros((X_tr.shape[1], y_tr.max()+1), dtype=np.float32)
    print("| Epoch | Train Loss | Train Err | Test Loss | Test Err |")
    for epoch in range(epochs):
        if not cpp:
            softmax_regression_epoch(X_tr, y_tr, theta, lr=lr, batch=batch)
        else:
            # softmax_regression_epoch_cpp  # (C++ extension, not included)(X_tr, y_tr, theta, lr=lr, batch=batch)
        train_loss, train_err = loss_err(X_tr @ theta, y_tr)
        test_loss, test_err = loss_err(X_te @ theta, y_te)
        print("|  {:>4} |    {:.5f} |   {:.5f} |   {:.5f} |  {:.5f} |"\
              .format(epoch, train_loss, train_err, test_loss, test_err))

    if visualize_preds:
        # Visualize model predictions
        from python.needle.utils.visualize_mnist import visualize_mnist_epoch
        final_pred_logits = X_te @ theta
        for digit in range(0, 10):
            visualize_mnist_epoch(final_pred_logits, X_te, 1, 28, 28, y_te, digit=digit, top_k=5)

def train_nn(X_tr, y_tr, X_te, y_te, hidden_dim = 500,
             epochs=10, lr=0.5, batch=100, visualize_preds: bool = False):
    """ Example function to train two layer neural network """
    n, k = X_tr.shape[1], y_tr.max() + 1
    np.random.seed(0)
    W1 = np.random.randn(n, hidden_dim).astype(np.float32) / np.sqrt(hidden_dim)
    W2 = np.random.randn(hidden_dim, k).astype(np.float32) / np.sqrt(k)

    print("| Epoch | Train Loss | Train Err | Test Loss | Test Err |")
    for epoch in range(epochs):
        nn_epoch(X_tr, y_tr, W1, W2, lr=lr, batch=batch)
        train_loss, train_err = loss_err(np.maximum(X_tr@W1,0)@W2, y_tr)
        test_loss, test_err = loss_err(np.maximum(X_te@W1,0)@W2, y_te)
        print("|  {:>4} |    {:.5f} |   {:.5f} |   {:.5f} |  {:.5f} |"\
              .format(epoch, train_loss, train_err, test_loss, test_err))

    if visualize_preds:
        # Visualize model predictions
        from python.needle.utils.visualize_mnist import visualize_mnist_epoch
        final_pred_logits = np.maximum(X_te @ W1, 0) @ W2
        for digit in range(0, 10):
            visualize_mnist_epoch(final_pred_logits, X_te, 1, 28, 28, y_te, digit=digit, top_k=5)


if __name__ == "__main__":
    X_tr, y_tr = parse_mnist("data/train-images-idx3-ubyte.gz",
                             "data/train-labels-idx1-ubyte.gz")
    X_te, y_te = parse_mnist("data/t10k-images-idx3-ubyte.gz",
                             "data/t10k-labels-idx1-ubyte.gz")

    print("Training softmax regression")
    train_softmax(X_tr, y_tr, X_te, y_te, epochs=10, lr = 0.1)

    print("\nTraining two layer neural network w/ 100 hidden units")
    train_nn(X_tr, y_tr, X_te, y_te, hidden_dim=100, epochs=20, lr = 0.2)

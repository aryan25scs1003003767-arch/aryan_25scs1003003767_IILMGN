import random



def conv2d(input_matrix, kernel):
    """Perform a 2D convolution (valid padding, stride=1)"""
    kernel_size = len(kernel)
    output_size = len(input_matrix) - kernel_size + 1
    output = [[0]*output_size for _ in range(output_size)]
    for i in range(output_size):
        for j in range(output_size):
            s = 0
            for ki in range(kernel_size):
                for kj in range(kernel_size):
                    s += input_matrix[i+ki][j+kj] * kernel[ki][kj]
            output[i][j] = s
    return output

def relu(matrix):
    """Apply ReLU activation"""
    return [[max(0, x) for x in row] for row in matrix]

def max_pooling(matrix, pool_size=2):
    """Apply max pooling with given pool size"""
    output_size = len(matrix) // pool_size
    output = [[0]*output_size for _ in range(output_size)]
    for i in range(output_size):
        for j in range(output_size):
            pool_region = [matrix[i*pool_size + m][j*pool_size + n] 
                           for m in range(pool_size) for n in range(pool_size)]
            output[i][j] = max(pool_region)
    return output

def flatten(matrix):
    """Flatten 2D matrix to 1D list"""
    return [x for row in matrix for x in row]

def dense_layer(inputs, weights, biases):
    """Simple dense layer"""
    output = []
    for neuron_weights, bias in zip(weights, biases):
        s = sum(i*w for i, w in zip(inputs, neuron_weights)) + bias
        output.append(s)
    return output

def softmax(logits):
    """Softmax activation"""
    max_logit = max(logits)
    exps = [pow(2.71828, l - max_logit) for l in logits]
    sum_exps = sum(exps)
    return [e / sum_exps for e in exps]



class ShallowCNN:
    def __init__(self):
        
        self.conv1_kernel = [[random.uniform(-1,1) for _ in range(3)] for _ in range(3)]
        self.conv2_kernel = [[random.uniform(-1,1) for _ in range(3)] for _ in range(3)]
        
        self.dense_weights = [[random.uniform(-1,1)]]  # single neuron for demo
        self.dense_biases = [0.0]

    def forward(self, x):
        
        c1 = conv2d(x, self.conv1_kernel)
        r1 = relu(c1)
        p1 = max_pooling(r1, 2)
        c2 = conv2d(p1, self.conv2_kernel)
        r2 = relu(c2)
        p2 = max_pooling(r2, 1)  
        flat = flatten(p2)
        dense_out = dense_layer(flat, self.dense_weights, self.dense_biases)
        probs = softmax(dense_out + [0])   
        return probs


def predict_wildlife_corridor(image):
    """
    Dummy corridor prediction: mark pixels > threshold as corridor
    image: 2D list of floats (0-1)
    returns: 2D list of 0/1 mask
    """
    threshold = 0.6
    mask = [[1 if pixel > threshold else 0 for pixel in row] for row in image]
    return mask



def print_matrix(matrix):
    for row in matrix:
        print(' '.join(f"{v:.2f}" for v in row))

def main():

    rf_image = [[random.uniform(0,1) for _ in range(8)] for _ in range(8)]
    print("Input RF Spectrogram (8x8):")
    print_matrix(rf_image)

    cnn = ShallowCNN()
    probs = cnn.forward(rf_image)
    print("\nSuspicious RF Beacon/Jammer Detection Probabilities:")
    print(f"Normal: {probs[0]:.3f}, Suspicious: {probs[1]:.3f}")

    sat_image = [[random.uniform(0,1) for _ in range(10)] for _ in range(10)]
    print("\nSatellite Image (10x10):")
    print_matrix(sat_image)

    corridor_mask = predict_wildlife_corridor(sat_image)
    print("\nPredicted Wildlife Corridor Mask (1=Corridor):")
    print_matrix(corridor_mask)

if __name__ == "__main__":
    main()

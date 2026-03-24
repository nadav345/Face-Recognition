import pickle
from pathlib import Path
import numpy as np
import cv2

def test_accuracy():
    '''
    Load model, split the data to train/test folders with different pgms, and return the model accuracy in identifying the test
    Train data will be fetched from the model created in load_faces.py
    Test data will be automatically fetched from /test folder
    '''
    model = load_model()
    accuracy = test(model)
    print(accuracy)

def load_model(model_path='model.pkl'):
    """Loads the Eigenface model bundle from a pickle file"""
    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        print(f"Model loaded successfully. Components: {model['metadata']['n_components']}")
        print(f"Information Retained: {model['metadata']['explained_varience']:.2%}")
        return model
    except FileNotFoundError:
        print("Error: model.pkl not found. Run 'load_faces.py' first.")
        return None


def test(model, data_path='test'):
    '''
    Loads test data from given parent folder path
    Gets the coordinate vector with the orthonormal basis from the model
    Matches it to a person using nearest neighbor, counting the successes
    '''
    successes = 0  # Set up a correct identification counter

    pgms = list(Path(data_path).rglob('*.pgm'))  # Load the test pgms

    for test_pgm in pgms:

        img = cv2.imread(test_pgm, cv2.IMREAD_GRAYSCALE) / 255  # Rescale it to 0-1 values 
        test_weights = get_weights(img, model)  # Get coordinate vector
        person, _ = identify_person(test_weights, model)  # Identify person
        if person == test_pgm.parent.name:
            successes += 1  # Add to counter if identification was successful

    return successes / len(pgms) if len(pgms) != 0 else None


def get_weights(A: np.ndarray, model):
    '''
    Get the coordinate vector for the basis
    '''
    flattened = A.flatten()  # Flaten the grayscale matrix
    cent_vec = flattened - model["mean_face"].flatten()  # Substract the mean vector from the model
    weights = model["basis"].T @ cent_vec  # Get the weights (orthonormal base)
    return weights.flatten()


def identify_person(unknown_weights, model):
    '''
    Takes new coordinate vector and model as input, 
    identifies a person from the model using min distance from every face
    '''
    shortest_dist, person_fit = np.inf, 'None'  # Set variables
    
    # Loop on all faces in model
    for person, d in model['weights'].items(): 
        for image, weights in d.items():
            dist = np.linalg.norm(unknown_weights - weights)  # Get the distance between coordinates
            # Check if current person has the minimum distance, if so, update person_fit
            if dist < shortest_dist:
                shortest_dist = dist
                person_fit = person
    return person_fit, shortest_dist  # Return the closest person found, and the distance between coordinates


if __name__ == "__main__":
    test_accuracy()
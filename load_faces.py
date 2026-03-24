import cv2
from pathlib import Path
from collections import defaultdict
import numpy as np
import pickle

def main(data_path='data'):
    '''
    Loads all pgm files into a model that will be used to recognize faces from the given database
    The input pgms will be taken from /data folder as default
    '''
    pgms = list(Path(data_path).rglob('*.pgm'))  # Get all pgm files in folders and subfolders
    A = load_faces_mat(pgms)
    weights, basis, mean_face, explained_varience = get_orthonormal_basis_coords(A)
    save_model_bundle(weights, basis, mean_face, pgms, 50, explained_varience)
    

def load_faces_mat(pgms):
    '''
    Input: list of all pgm files paths for the database
    Output: matrix with flattened pixel matrices (vectors) as columns
    '''

    im0 = cv2.imread(pgms[0], cv2.IMREAD_GRAYSCALE)

    A = np.zeros((im0.shape[0]*im0.shape[1], len(pgms)))  # Create a zeros matrix for filling

    for i, path in enumerate(pgms):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE) / 255  # Normalize so values are 0-1 to avoid big numbers
        A[:, i] = img.flatten()  # Fill relevant column with flattened vector
    
    return A

def get_orthonormal_basis_coords(A):
    '''
    Input: matrix of flattened pgms as columns as returned from load_faces_mat
    Output: weights - coordinate vector, A_evecs_norm - orthonormal basis, mean_vec - mean "face vector", 
    explained_varience - How much of the face "data" was kept (determined by how many and how large the eigen values that were taken)
    Phases:
    1. Center all "face vectors" by substracting the mean vector
    2. Creates a small covariance matrix AtA to avoid the computational cost of the giant AAt matrix
    3. Find all eigen values and vectors of the covariance matrix (Symmetrical - hence eigh which is faster)
    4. Get 50 largest eigen values and their corresponding vectors (Orthogonal)
    5. Normalize to get an orthonormal basis from the vector space
    6. Get the basis coordinate vector for each face and store as "weights"
    '''
    mean_vec = np.mean(A, axis=1).reshape(-1, 1)  # Get the mean face vector from all columns

    cent_A = A - mean_vec  # Substract the mean from all vectors

    covariance_A_t = cent_A.T @ cent_A  # Get the covariance matrix (small)

    evals, evecs = np.linalg.eigh(covariance_A_t)  # Get eigen values and vectors of small matrix

    idx = np.argsort(evals)[::-1]  # Sort from largest to smallest
    evals = evals[idx]
    evecs = evecs[:, idx]

    # Get the 50 largest eigen values, and get the eigen vectors of the large matrix by multiplying by it.
    A_evals, A_evecs = evals[:50], cent_A @ evecs[:, :50]

    # Normalize the vectors for an orthonormal basis
    norm = np.linalg.norm(A_evecs, axis=0) 
    A_evecs_norm = A_evecs / norm

    # Get the coordinate vector of each face vector by the orthinormal basis
    weights = A_evecs_norm.T @ cent_A 

    explained_varience = sum(A_evals) / sum(evals) if sum(evals) != 0 else 0  # How much data was retained

    return weights, A_evecs_norm, mean_vec, explained_varience


def save_model_bundle(weights, basis, mean_vec, pgms, n_components, explained_varience, dest_path='model.pkl'):
    '''
    Wraps the data collected in a "bundle", saves it as pickle for further use in recognizing later
    '''
    # Creates a nested dictionary where the keys are the names, 
    # values are dictionaries of keys as image name, and values of coordinate vector for the basis
    weights_dict = defaultdict(dict)  
    for i, path in enumerate(pgms):
        weights_dict[path.parent.name][path.name] = weights[:, i]

    # Get an image for the images shape
    im0 = cv2.imread(pgms[0], cv2.IMREAD_GRAYSCALE)

    # Wrap data in bundle as a dictionary
    model_bundle = {
            "weights": weights_dict,
            "basis": basis,
            "mean_face": mean_vec,
            "metadata": {
                "n_components": n_components,
                "explained_varience": explained_varience,
                "img_shape": im0.shape,
                "precision": "float64"
            }
        }
    
    # Save the data as pickle
    with open(dest_path, 'wb') as f:
        pickle.dump(model_bundle, f)

if __name__ == "__main__":
    main()
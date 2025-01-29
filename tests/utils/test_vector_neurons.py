from acorn.utils.vector_neuron_layers import *

from scipy.spatial.transform import Rotation as R


def test_equivariant_sequential():
    ''' 
    Test the equivariance under SO(3) transform on a few triangles
    '''

    triangles = [
        np.array([[1, 1, 1], [5, 1, 1], [3, 4, 2]]),
        np.array([[1, 2, 3], [2, 2, 1], [4, 4, 4]]),
        np.array([[-1, 2, 3], [2, -2, 2], [-4, 3, 3]]),
    ]

    T = R.from_euler('x', 12, degrees=True).as_matrix() @ R.from_euler('y', 112, degrees=True).as_matrix() @ R.from_euler('z', 145, degrees=True).as_matrix()

    def transform_triangles(triangles):
        return [ 
            np.array([ T @ p for p in triangle ]) for triangle in triangles
        ]

    transformed_triangles = transform_triangles(triangles)

    network = make_vn_mlp(3, [6, 3], output_activation=True)

    input_untransformed = torch.Tensor(np.array(triangles)).unsqueeze(-1)
    input_transformed = torch.Tensor(np.array(transformed_triangles)).unsqueeze(-1)
   
    with torch.no_grad():
        output_transformed = network(input_transformed).numpy()
        output_untransformed = network(input_untransformed)
        output_untransformed_transformed = transform_triangles(output_untransformed.numpy())

    assert ((output_untransformed_transformed - output_transformed) < 1e-5).all()



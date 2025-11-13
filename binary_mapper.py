"""
Binary Mapping Module - EXACT IMPLEMENTATION FROM PAPER
Transforms 512D floating-point features into compact binary representations
using distance-based quantization with Gram-Schmidt orthogonalization.
"""

import numpy as np


class BinaryMapper:
    """
    Implements the EXACT distance-based binary mapping algorithm from the paper.
    
    Algorithm:
    1. Generate two random projection matrices R1, R2
    2. Apply Gram-Schmidt orthogonalization
    3. Apply random per-column scaling
    4. For feature y, compute d1[i] = ||y - R1[:,i]||²
    5. Quantize distances to 8-bit values (0-255)
    6. Output pairs (b1[i], b2[i])
    """
    
    def __init__(self, input_dim=512, output_length=40, tau=1.0, seed=42):
        """
        Initialize binary mapper with projection matrices.
        
        Args:
            input_dim: Dimension of input feature vector (512 for FaceNet)
            output_length: Number of binary pairs to generate (40 pairs = 80 bytes)
            tau: Parameter for random matrix generation
            seed: Random seed for reproducibility
        """
        np.random.seed(seed)
        self.N = input_dim  # 512
        self.M = output_length  # 40 pairs = 80 total values
        self.tau = tau
        self.seed = seed
        
        # Generate projection matrices EXACTLY as specified in paper
        print(f"Generating projection matrices: {self.N}×{self.M}...")
        self.R1, self.R2 = self._generate_projection_matrices()
        print(f"✓ Binary mapper initialized (output: {self.M} pairs, {self.M*2} bytes)")
    
    def _gram_schmidt(self, matrix):
        """
        Gram-Schmidt orthogonalization.
        
        Args:
            matrix: Input matrix of shape (N, M)
            
        Returns:
            Orthonormal matrix Q of shape (N, M)
        """
        Q = np.zeros_like(matrix)
        for i in range(matrix.shape[1]):
            q = matrix[:, i].copy()
            # Subtract projections onto previous orthonormal vectors
            for j in range(i):
                q = q - np.dot(Q[:, j], q) * Q[:, j]
            # Normalize
            norm = np.linalg.norm(q)
            if norm > 1e-10:
                Q[:, i] = q / norm
            else:
                # Handle zero vector case
                Q[:, i] = 0
        return Q
    
    def _generate_projection_matrices(self):
        """
        EXACT IMPLEMENTATION FROM PAPER:
        1. Generate random matrices uniformly in [0, tau]
        2. Apply Gram-Schmidt orthogonalization to get orthonormal matrices
        3. Apply random per-column scaling
        
        Returns:
            Tuple of (R1, R2) projection matrices, each of shape (N, M)
        """
        # Step 1: Generate random matrices uniformly in [0, tau]
        R1_raw = np.random.uniform(0, self.tau, (self.N, self.M))
        R2_raw = np.random.uniform(0, self.tau, (self.N, self.M))
        
        # Step 2: Apply Gram-Schmidt to get orthonormal matrices
        Q1 = self._gram_schmidt(R1_raw)
        Q2 = self._gram_schmidt(R2_raw)
        
        # Step 3: Apply random per-column scaling
        scale1 = np.random.uniform(0.5, 2.0, self.M)
        scale2 = np.random.uniform(0.5, 2.0, self.M)
        
        R1 = Q1 * scale1[np.newaxis, :]
        R2 = Q2 * scale2[np.newaxis, :]
        
        return R1, R2
    
    def map_to_binary(self, feature_vector):
        """
        EXACT ALGORITHM: Distance-based quantization.
        
        For feature vector y:
        1. Compute d1[i] = ||y - R1[:,i]||²  (Euclidean distance squared)
        2. Compute d2[i] = ||y - R2[:,i]||²
        3. Quantize to 8-bit values (0-255)
        4. Return pairs (b1[i], b2[i])
        
        Args:
            feature_vector: numpy array of shape (N,) where N=512
            
        Returns:
            Binary template of shape (M, 2) with uint8 values
        """
        if feature_vector.shape[0] != self.N:
            raise ValueError(f"Feature must be {self.N}-dimensional, got {feature_vector.shape[0]}")
        
        # Compute Euclidean distances squared
        d1 = np.zeros(self.M)
        d2 = np.zeros(self.M)
        
        for i in range(self.M):
            # ||y - R1[:,i]||²
            diff1 = feature_vector - self.R1[:, i]
            d1[i] = np.dot(diff1, diff1)
            
            # ||y - R2[:,i]||²
            diff2 = feature_vector - self.R2[:, i]
            d2[i] = np.dot(diff2, diff2)
        
        # Quantize to 8-bit values (0-255)
        b1 = self._quantize_to_8bit(d1)
        b2 = self._quantize_to_8bit(d2)
        
        # Return as pairs: shape (M, 2)
        binary_template = np.column_stack((b1, b2)).astype(np.uint8)
        
        return binary_template
    
    def _quantize_to_8bit(self, distances):
        """
        Linear quantization of distances to 0-255 range.
        
        Args:
            distances: Array of distance values
            
        Returns:
            Array of uint8 values in range [0, 255]
        """
        d_min = distances.min()
        d_max = distances.max()
        
        # Handle edge case where all distances are identical
        if d_max - d_min < 1e-10:
            return np.zeros_like(distances, dtype=np.uint8)
        
        # Linear scaling to [0, 255]
        normalized = (distances - d_min) / (d_max - d_min)
        quantized = np.round(normalized * 255).astype(np.uint8)
        
        return quantized
    
    def compute_hamming_distance(self, template1, template2):
        """
        Compute Hamming distance between two binary templates.
        
        Args:
            template1: Binary template of shape (M, 2)
            template2: Binary template of shape (M, 2)
            
        Returns:
            Hamming distance (number of differing bytes)
        """
        return np.sum(template1.flatten() != template2.flatten())
    
    def compute_similarity(self, template1, template2):
        """
        Compute similarity score between two binary templates.
        
        Args:
            template1: Binary template of shape (M, 2)
            template2: Binary template of shape (M, 2)
            
        Returns:
            Similarity score in [0, 1] where 1 = identical
        """
        total_bytes = template1.size
        matching_bytes = np.sum(template1.flatten() == template2.flatten())
        return matching_bytes / total_bytes
    
    def map_to_binary_stable(self, feature_vector, use_smoothing=True):
        """
        ENHANCED: Stability-improved binary mapping with smoothed quantization.
        
        Key improvements over standard map_to_binary:
        1. Uses Gaussian smoothing on distance vectors to reduce noise
        2. Adaptive bin width based on distance distribution
        3. Reduces sensitivity to small feature variations
        
        This addresses the binary quantization instability problem while
        maintaining discriminative power.
        
        Args:
            feature_vector: numpy array of shape (N,) where N=512
            use_smoothing: Whether to apply Gaussian smoothing (default: True)
            
        Returns:
            Binary template of shape (M, 2) with uint8 values
        """
        if feature_vector.shape[0] != self.N:
            raise ValueError(f"Feature must be {self.N}-dimensional, got {feature_vector.shape[0]}")
        
        # Compute Euclidean distances squared (same as original algorithm)
        d1 = np.zeros(self.M)
        d2 = np.zeros(self.M)
        
        for i in range(self.M):
            # ||y - R1[:,i]||²
            diff1 = feature_vector - self.R1[:, i]
            d1[i] = np.dot(diff1, diff1)
            
            # ||y - R2[:,i]||²
            diff2 = feature_vector - self.R2[:, i]
            d2[i] = np.dot(diff2, diff2)
        
        # IMPROVEMENT: Apply Gaussian smoothing to reduce noise sensitivity
        if use_smoothing and self.M >= 3:
            from scipy.ndimage import gaussian_filter1d
            # Smooth with sigma=0.5 to reduce high-frequency noise
            d1 = gaussian_filter1d(d1, sigma=0.5, mode='nearest')
            d2 = gaussian_filter1d(d2, sigma=0.5, mode='nearest')
        
        # IMPROVEMENT: Use adaptive quantization with tolerance bands
        b1 = self._quantize_adaptive(d1, tolerance=2)
        b2 = self._quantize_adaptive(d2, tolerance=2)
        
        # Return as pairs: shape (M, 2)
        binary_template = np.column_stack((b1, b2)).astype(np.uint8)
        
        return binary_template
    
    def _quantize_adaptive(self, distances, tolerance=2):
        """
        ENHANCED: Adaptive quantization with tolerance bands.
        
        Instead of sharp quantization boundaries that cause instability,
        this method creates "stability zones" around bin centers.
        Values near boundaries are rounded to nearest bin center,
        reducing sensitivity to small variations.
        
        Args:
            distances: Array of distance values
            tolerance: Tolerance band width (default: 2)
            
        Returns:
            Array of uint8 values in range [0, 255]
        """
        d_min = distances.min()
        d_max = distances.max()
        
        # Handle edge case where all distances are identical
        if d_max - d_min < 1e-10:
            return np.full_like(distances, 128, dtype=np.uint8)
        
        # Normalize to [0, 255]
        normalized = (distances - d_min) / (d_max - d_min) * 255
        
        # Apply tolerance: round to nearest multiple of (tolerance * 2)
        # This creates stability zones and reduces boundary crossing
        quantized = np.zeros_like(normalized, dtype=np.uint8)
        bin_width = tolerance * 2
        
        for i, val in enumerate(normalized):
            # Round to nearest bin center
            bin_center = np.round(val / bin_width) * bin_width
            quantized[i] = np.clip(bin_center, 0, 255).astype(np.uint8)
        
        return quantized
    
    def compute_template_stability_score(self, template1, template2):
        """
        NEW: Compute stability score between two binary templates.
        
        This combines Hamming distance and L1 distance to provide
        a more nuanced similarity measure than simple byte matching.
        
        Returns score in [0, 1] where 1 = identical templates.
        
        Args:
            template1: Binary template of shape (M, 2)
            template2: Binary template of shape (M, 2)
            
        Returns:
            Stability score in [0, 1]
        """
        flat1 = template1.flatten()
        flat2 = template2.flatten()
        
        total_bytes = len(flat1)
        
        # Hamming distance (number of differing bytes)
        hamming = np.sum(flat1 != flat2)
        hamming_score = 1.0 - (hamming / total_bytes)
        
        # L1 distance (magnitude of differences)
        l1_distance = np.sum(np.abs(flat1.astype(int) - flat2.astype(int)))
        max_l1 = total_bytes * 255
        l1_score = 1.0 - (l1_distance / max_l1)
        
        # Combined score (equal weight)
        stability_score = 0.5 * hamming_score + 0.5 * l1_score
        
        return stability_score


# Test the binary mapper
if __name__ == "__main__":
    print("="*60)
    print("BINARY MAPPER TEST")
    print("="*60)
    
    # Create mapper
    mapper = BinaryMapper(input_dim=512, output_length=40, tau=1.0, seed=42)
    
    print(f"\nProjection matrix R1 shape: {mapper.R1.shape}")
    print(f"Projection matrix R2 shape: {mapper.R2.shape}")
    
    # Test with random feature vector
    test_feature = np.random.randn(512)
    test_feature = test_feature / np.linalg.norm(test_feature)  # L2 normalize
    
    binary_template = mapper.map_to_binary(test_feature)
    print(f"\nBinary template shape: {binary_template.shape}")
    print(f"Binary template dtype: {binary_template.dtype}")
    print(f"Binary template size: {binary_template.size} bytes")
    print(f"Sample values (first 5 pairs):\n{binary_template[:5]}")
    
    # Test with same feature (should get same template)
    binary_template2 = mapper.map_to_binary(test_feature)
    hamming = mapper.compute_hamming_distance(binary_template, binary_template2)
    print(f"\nHamming distance (same feature): {hamming}")
    assert hamming == 0, "Same feature should produce identical template"
    
    # Test with slightly different feature
    test_feature_noisy = test_feature + np.random.randn(512) * 0.01
    test_feature_noisy = test_feature_noisy / np.linalg.norm(test_feature_noisy)
    binary_template3 = mapper.map_to_binary(test_feature_noisy)
    hamming = mapper.compute_hamming_distance(binary_template, binary_template3)
    similarity = mapper.compute_similarity(binary_template, binary_template3)
    print(f"Hamming distance (noisy feature): {hamming}")
    print(f"Similarity (noisy feature): {similarity:.3f}")
    
    print("\n✓ Binary mapper working correctly")

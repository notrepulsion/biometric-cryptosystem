"""
System Evaluator - exact metrics from the paper.
Evaluates the biometric cryptosystem with GAR, FAR, FRR metrics and can persist results.
Enhanced with statistical rigor: confidence intervals, per-identity analysis, standard deviations.
"""

import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from biometric_cryptosystem import BiometricCryptosystem


class SystemEvaluator:
    """
    Evaluates biometric cryptosystem with EXACT metrics from the paper:
    - GAR (Genuine Accept Rate): Legitimate user recovery success rate
    - FAR (False Accept Rate): Impostor attack success rate  
    - FRR (False Reject Rate): Legitimate user rejection rate = 1 - GAR
    """
    
    def __init__(self, cryptosystem: BiometricCryptosystem):
        """
        Initialize evaluator with cryptosystem instance.
        
        Args:
            cryptosystem: Initialized BiometricCryptosystem instance
        """
        self.system = cryptosystem
        self.results = defaultdict(list)
    
    def _wilson_score_interval(self, successes: int, trials: int, confidence: float = 0.95) -> tuple:
        """
        Calculate Wilson score confidence interval for a proportion.
        
        This is more accurate than normal approximation for small sample sizes.
        
        Args:
            successes: Number of successes
            trials: Total number of trials
            confidence: Confidence level (default 0.95 for 95% CI)
            
        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        if trials == 0:
            return (0.0, 0.0)
        
        # Z-score for confidence level
        z_scores = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}
        z = z_scores.get(confidence, 1.96)
        
        p_hat = successes / trials
        denominator = 1 + (z**2 / trials)
        center = (p_hat + (z**2 / (2 * trials))) / denominator
        margin = (z * math.sqrt((p_hat * (1 - p_hat) / trials) + (z**2 / (4 * trials**2)))) / denominator
        
        lower = max(0.0, center - margin)
        upper = min(1.0, center + margin)
        
        return (lower, upper)
    
    def _calculate_standard_deviation(self, values: List[float]) -> float:
        """
        Calculate standard deviation of a list of values.
        
        Args:
            values: List of numeric values
            
        Returns:
            Standard deviation
        """
        if len(values) < 2:
            return 0.0
        
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
        return math.sqrt(variance)
    
    def evaluate_on_dataset(
        self,
        dataset_path: str,
        num_identities: int = 10,
        save_metrics_path: Optional[str] = None,
    ) -> Dict:
        """
        Run complete evaluation on a face dataset.
        
        Dataset structure expected:
        dataset_path/
        ├── person1/
        │   ├── img1.jpg
        │   ├── img2.jpg
        │   └── ... (at least 5 images)
        ├── person2/
        │   └── ...
        
        Uses first 4 images for enrollment, remaining for testing.
        
        Args:
            dataset_path: Path to dataset directory
            num_identities: Number of identities to test
            
        Returns:
            Dictionary with evaluation results
        """
        print("\n" + "="*60)
        print("BIOMETRIC CRYPTOSYSTEM EVALUATION")
        print("="*60)
        
        # Load dataset
        print(f"\nLoading dataset from: {dataset_path}")
        identities = self._load_dataset(dataset_path, num_identities)
        
        if len(identities) == 0:
            print("❌ No valid identities found in dataset")
            return {}
        
        print(f"✓ Loaded {len(identities)} identities")
        
        # Enrollment phase
        print("\n" + "-"*60)
        print("PHASE 1: ENROLLMENT")
        print("-"*60)
        
        user_keys = {}
        enrolled_count = 0
        
        for person in identities:
            success, key = self.system.enroll_user(
                person['id'], 
                person['enrollment']
            )
            if success:
                user_keys[person['id']] = key
                enrolled_count += 1
        
        print(f"\n✓ Enrolled {enrolled_count}/{len(identities)} users")
        
        if enrolled_count == 0:
            print("❌ No users enrolled successfully")
            return {}
        
        # Testing phase
        print("\n" + "-"*60)
        print("PHASE 2: GENUINE AUTHENTICATION ATTEMPTS")
        print("-"*60)
        
        genuine_attempts = 0
        genuine_successes = 0
        genuine_failures = []
        per_identity_results = {}  # NEW: Track per-identity success rates
        
        # Genuine attempts (user recovering their own key)
        for person in identities:
            if person['id'] not in user_keys:
                continue
            
            true_key = user_keys[person['id']]
            person_successes = 0
            person_attempts = 0
            
            for test_img in person['test']:
                recovered_key = self.system.recover_secret_key(
                    person['id'], 
                    test_img
                )
                
                genuine_attempts += 1
                person_attempts += 1
                
                if recovered_key is not None and recovered_key == true_key:
                    genuine_successes += 1
                    person_successes += 1
                else:
                    genuine_failures.append(person['id'])
            
            # NEW: Store per-identity results
            per_identity_results[person['id']] = {
                'attempts': person_attempts,
                'successes': person_successes,
                'success_rate': person_successes / person_attempts if person_attempts > 0 else 0
            }
        
        # Impostor attempts
        print("\n" + "-"*60)
        print("PHASE 3: IMPOSTOR ATTACK ATTEMPTS")
        print("-"*60)
        
        impostor_attempts = 0
        impostor_successes = 0
        security_breaches = []
        
        # Test subset of impostor combinations (all-vs-all can be expensive)
        max_impostor_tests = min(200, len(identities) * (len(identities) - 1))
        impostor_pairs = []
        
        for attacker in identities:
            for victim in identities:
                if attacker['id'] == victim['id']:
                    continue
                if victim['id'] not in user_keys:
                    continue
                impostor_pairs.append((attacker, victim))
        
        # Randomly sample if too many
        if len(impostor_pairs) > max_impostor_tests:
            impostor_pairs = random.sample(impostor_pairs, max_impostor_tests)
        
        print(f"Testing {len(impostor_pairs)} impostor attack scenarios...")
        
        for attacker, victim in impostor_pairs:
            true_key = user_keys[victim['id']]
            
            # Use first test image from attacker
            if len(attacker['test']) == 0:
                continue
            
            attack_img = attacker['test'][0]
            
            recovered_key = self.system.recover_secret_key(
                victim['id'],      # Claiming to be victim
                attack_img         # Using attacker's face
            )
            
            impostor_attempts += 1
            
            if recovered_key is not None and recovered_key == true_key:
                impostor_successes += 1
                security_breaches.append((attacker['id'], victim['id']))
                print(f"⚠️  SECURITY BREACH: {attacker['id']} recovered {victim['id']}'s key!")
        
        # Calculate EXACT metrics from paper
        print("\n" + "="*60)
        print("EVALUATION RESULTS")
        print("="*60)
        
        GAR = genuine_successes / genuine_attempts if genuine_attempts > 0 else 0
        FAR = impostor_successes / impostor_attempts if impostor_attempts > 0 else 0
        FRR = 1 - GAR
        
        # NEW: Calculate confidence intervals (95% CI using Wilson score)
        gar_ci = self._wilson_score_interval(genuine_successes, genuine_attempts)
        far_ci = self._wilson_score_interval(impostor_successes, impostor_attempts)
        frr_ci = (1 - gar_ci[1], 1 - gar_ci[0])  # FRR = 1 - GAR, so CI is inverted
        
        # NEW: Calculate per-identity standard deviation
        identity_success_rates = [result['success_rate'] for result in per_identity_results.values()]
        gar_std = self._calculate_standard_deviation(identity_success_rates)
        
        results = {
            # Core metrics
            'GAR': GAR,
            'FAR': FAR,
            'FRR': FRR,
            
            # NEW: Statistical rigor
            'confidence_intervals': {
                'GAR_95CI': {'lower': gar_ci[0], 'upper': gar_ci[1]},
                'FAR_95CI': {'lower': far_ci[0], 'upper': far_ci[1]},
                'FRR_95CI': {'lower': frr_ci[0], 'upper': frr_ci[1]}
            },
            'standard_deviations': {
                'GAR_std': gar_std
            },
            'per_identity_results': per_identity_results,
            
            # Original metrics
            'num_identities': len(identities),
            'enrolled_users': enrolled_count,
            'genuine_attempts': genuine_attempts,
            'genuine_successes': genuine_successes,
            'impostor_attempts': impostor_attempts,
            'impostor_successes': impostor_successes,
            'security_breaches': security_breaches,
            'genuine_failures': genuine_failures,
            'dataset_path': os.path.abspath(dataset_path),
            'binary_length': getattr(self.system.binary_mapper, 'M', None),
            'error_tolerance': getattr(self.system.fuzzy_vault, 'error_tolerance', None)
        }
        
        # Print formatted results
        self._print_results(results)

        if save_metrics_path:
            self._persist_results(results, save_metrics_path)
        
        return results
    
    def _load_dataset(self, dataset_path: str, num_identities: int) -> List[Dict]:
        """
        Load dataset from directory structure.
        
        Args:
            dataset_path: Path to dataset
            num_identities: Maximum number of identities to load
            
        Returns:
            List of identity dictionaries
        """
        identities = []
        
        if not os.path.exists(dataset_path):
            print(f"⚠️  Dataset path does not exist: {dataset_path}")
            return identities
        
        # Get all person directories
        person_dirs = sorted(
            [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]
        )

        for person_dir in person_dirs:
            person_path = os.path.join(dataset_path, person_dir)
            
            # Get all image files
            images = sorted([
                os.path.join(person_path, f) 
                for f in os.listdir(person_path) 
                if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp'))
            ])
            
            # Need at least 5 images (4 for enrollment, 1 for testing)
            # Use images 0,1,2,3 for enrollment and image 4 for testing
            if len(images) >= 5:
                identities.append({
                    'id': person_dir,
                    'enrollment': images[:4],     # img 01-04 for enrollment
                    'test': [images[4]]          # img 05 for testing
                })
            
            if len(identities) >= num_identities:
                break
        
        return identities
    
    def _print_results(self, results: Dict):
        """
        Print formatted evaluation results.
        
        Args:
            results: Results dictionary
        """
        print(f"\nDataset: {results['num_identities']} identities")
        print(f"Enrolled Users: {results['enrolled_users']}")
        print(f"Genuine Attempts: {results['genuine_attempts']}")
        print(f"Impostor Attempts: {results['impostor_attempts']}")
        
        print("\n" + "-"*60)
        print("METRICS (as defined in paper)")
        print("-"*60)
        
        GAR = results['GAR']
        FAR = results['FAR']
        FRR = results['FRR']
        
        print(f"Genuine Accept Rate (GAR) = {results['genuine_successes']}/{results['genuine_attempts']} = {GAR:.1%}")
        print(f"False Accept Rate (FAR) = {results['impostor_successes']}/{results['impostor_attempts']} = {FAR:.1%}")
        print(f"False Reject Rate (FRR) = 1 - GAR = {FRR:.1%}")
        
        # NEW: Display confidence intervals and statistical rigor
        if 'confidence_intervals' in results:
            print("\n" + "-"*60)
            print("STATISTICAL ANALYSIS")
            print("-"*60)
            
            gar_ci = results['confidence_intervals']['GAR_95CI']
            far_ci = results['confidence_intervals']['FAR_95CI']
            frr_ci = results['confidence_intervals']['FRR_95CI']
            
            print(f"95% Confidence Intervals:")
            print(f"  GAR: [{gar_ci['lower']:.1%}, {gar_ci['upper']:.1%}]")
            print(f"  FAR: [{far_ci['lower']:.1%}, {far_ci['upper']:.1%}]")
            print(f"  FRR: [{frr_ci['lower']:.1%}, {frr_ci['upper']:.1%}]")
            
            if 'standard_deviations' in results:
                gar_std = results['standard_deviations'].get('GAR_std', 0)
                print(f"\nStandard Deviation:")
                print(f"  GAR std: {gar_std:.3f}")
            
            # Display per-identity results if available
            if 'per_identity_results' in results and results['per_identity_results']:
                print(f"\nPer-Identity Success Rates:")
                for identity, result in results['per_identity_results'].items():
                    success_rate = result['success_rate']
                    print(f"  {identity}: {result['successes']}/{result['attempts']} = {success_rate:.1%}")
        
        print("\n" + "-"*60)
        print("SUCCESS CRITERIA")
        print("-"*60)
        
        gar_pass = GAR >= 0.80
        far_pass = FAR <= 0.10
        frr_pass = FRR <= 0.20
        
        print(f"✓ GAR ≥ 80%: {'✓ PASS' if gar_pass else '✗ FAIL'} ({GAR:.1%})")
        print(f"✓ FAR ≤ 10%: {'✓ PASS' if far_pass else '✗ FAIL'} ({FAR:.1%})")
        print(f"✓ FRR ≤ 20%: {'✓ PASS' if frr_pass else '✗ FAIL'} ({FRR:.1%})")
        
        all_pass = gar_pass and far_pass and frr_pass
        
        print("\n" + "="*60)
        if all_pass:
            print("🎉 ALL CRITERIA MET - SYSTEM SUCCESSFUL!")
        else:
            print("⚠️  SOME CRITERIA NOT MET - SYSTEM NEEDS TUNING")
        print("="*60)
        
        # Warnings
        if FAR > 0:
            print(f"\n⚠️  WARNING: System has security vulnerabilities (FAR = {FAR:.1%})")
            if results['security_breaches']:
                print(f"   Security breaches: {len(results['security_breaches'])}")
        
        if GAR < 0.80:
            print(f"\n⚠️  WARNING: System has usability issues (GAR = {GAR:.1%})")
            if results['genuine_failures']:
                print(f"   Failed genuine attempts: {len(results['genuine_failures'])}")

    def _persist_results(self, results: Dict, save_path: str) -> None:
        """Persist evaluation metrics to ``save_path`` in JSON format."""

        output_path = Path(save_path).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        serialisable = {
            **results,
            'security_breaches': results['security_breaches'],
            'genuine_failures': results['genuine_failures'],
        }

        with output_path.open('w', encoding='utf-8') as handle:
            json.dump(serialisable, handle, indent=2, sort_keys=True)

        print(f"\nSaved evaluation metrics to {output_path}")


# Test the evaluator
if __name__ == "__main__":
    print("="*60)
    print("EVALUATOR MODULE TEST")
    print("="*60)
    print("\nEvaluator is ready to use.")
    print("\nUsage:")
    print("1. Initialize BiometricCryptosystem")
    print("2. Create SystemEvaluator(cryptosystem)")
    print("3. Call evaluate_on_dataset(dataset_path)")

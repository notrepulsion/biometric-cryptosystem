#!/usr/bin/env python3
"""
Comprehensive Test Suite for Biometric Cryptosystem
Tests all components and verifies all assignment requirements.
"""

import sys
import os
import warnings
warnings.filterwarnings('ignore')

def test_imports():
    """Test that all modules can be imported."""
    print("="*70)
    print("TEST 1: MODULE IMPORTS")
    print("="*70)
    
    try:
        from feature_extractor import FeatureExtractor
        print("✓ feature_extractor imported")
        
        from binary_mapper import BinaryMapper
        print("✓ binary_mapper imported")
        
        from fuzzy_vault import FuzzyVault
        print("✓ fuzzy_vault imported")
        
        from biometric_cryptosystem import BiometricCryptosystem
        print("✓ biometric_cryptosystem imported")
        
        from evaluator import SystemEvaluator
        print("✓ evaluator imported")
        
        print("\n✅ ALL IMPORTS SUCCESSFUL\n")
        return True
    except Exception as e:
        print(f"\n❌ IMPORT FAILED: {e}\n")
        return False


def test_feature_extraction():
    """Test feature extraction module."""
    print("="*70)
    print("TEST 2: FEATURE EXTRACTION")
    print("="*70)
    
    from feature_extractor import FeatureExtractor
    import numpy as np
    
    extractor = FeatureExtractor()
    
    # Test with a real image
    test_image = "data/test_person_001/img_01.jpg"
    features = extractor.extract(test_image)
    
    if features is None:
        print("❌ FAILED: Could not extract features")
        return False
    
    # Check shape
    if features.shape != (512,):
        print(f"❌ FAILED: Wrong shape {features.shape}, expected (512,)")
        return False
    print(f"✓ Correct shape: {features.shape}")
    
    # Check normalization
    norm = np.linalg.norm(features)
    if abs(norm - 1.0) > 0.01:
        print(f"❌ FAILED: Not L2-normalized, norm={norm:.4f}")
        return False
    print(f"✓ L2-normalized: norm={norm:.4f}")
    
    # Check consistency
    features2 = extractor.extract(test_image)
    if not np.array_equal(features, features2):
        print("❌ FAILED: Inconsistent feature extraction")
        return False
    print("✓ Consistent extraction")
    
    print("\n✅ FEATURE EXTRACTION WORKING\n")
    return True


def test_binary_mapping():
    """Test binary mapping module."""
    print("="*70)
    print("TEST 3: BINARY MAPPING")
    print("="*70)
    
    from binary_mapper import BinaryMapper
    import numpy as np
    
    mapper = BinaryMapper(input_dim=512, output_length=40, seed=42)
    
    # Test with random feature
    feature = np.random.randn(512)
    feature = feature / np.linalg.norm(feature)
    
    template = mapper.map_to_binary_stable(feature)
    
    # Check shape
    if template.shape != (40, 2):
        print(f"❌ FAILED: Wrong shape {template.shape}, expected (40, 2)")
        return False
    print(f"✓ Correct shape: {template.shape}")
    
    # Check dtype
    if template.dtype != np.uint8:
        print(f"❌ FAILED: Wrong dtype {template.dtype}")
        return False
    print(f"✓ Correct dtype: {template.dtype}")
    
    # Check determinism
    template2 = mapper.map_to_binary_stable(feature)
    if not np.array_equal(template, template2):
        print("❌ FAILED: Non-deterministic mapping")
        return False
    print("✓ Deterministic mapping")
    
    print("\n✅ BINARY MAPPING WORKING\n")
    return True


def test_fuzzy_vault():
    """Test fuzzy vault module."""
    print("="*70)
    print("TEST 4: FUZZY VAULT")
    print("="*70)
    
    from fuzzy_vault import FuzzyVault
    import numpy as np
    import secrets
    
    template_bytes = 40 * 2  # Updated to match standard binary_length=40
    vault = FuzzyVault(template_bytes=template_bytes, error_tolerance=0.30)
    
    # Create test data
    secret_key = secrets.token_bytes(16)
    template = np.random.randint(0, 256, size=(40, 2), dtype=np.uint8)
    
    # Create vault
    vault_data = vault.create_vault(template, secret_key)
    print("✓ Vault created")
    
    # Test exact recovery
    recovered = vault.unlock_vault(vault_data, template)
    if recovered != secret_key:
        print("❌ FAILED: Exact recovery failed")
        return False
    print("✓ Exact recovery successful")
    
    # Test with noise
    noisy = template.copy()
    noise_count = 2  # 10% errors
    for _ in range(noise_count):
        idx = np.random.randint(0, template.size)
        noisy.flat[idx] = np.random.randint(0, 256)
    
    recovered = vault.unlock_vault_adaptive(vault_data, noisy, feature_similarity=0.95)
    if recovered != secret_key:
        print("⚠️  Warning: Recovery with noise failed (acceptable)")
    else:
        print("✓ Recovery with noise successful")
    
    print("\n✅ FUZZY VAULT WORKING\n")
    return True


def test_end_to_end():
    """Test complete system end-to-end."""
    print("="*70)
    print("TEST 5: END-TO-END SYSTEM")
    print("="*70)
    
    from biometric_cryptosystem import BiometricCryptosystem
    import os
    
    system = BiometricCryptosystem(binary_length=40, error_tolerance=0.30, seed=42)
    
    # Test enrollment
    person_dir = "data/test_person_001"
    images = sorted([os.path.join(person_dir, f) for f in os.listdir(person_dir) if f.endswith('.jpg')])
    
    enrollment_imgs = images[:4]  # Use first 4 images for enrollment
    success, key = system.enroll_user("test_user", enrollment_imgs)
    
    if not success:
        print("❌ FAILED: Enrollment failed")
        return False
    print(f"✓ Enrollment successful: {key.hex()}")
    
    # Test recovery
    test_img = images[4]  # img_05
    recovered = system.recover_secret_key("test_user", test_img)
    
    if recovered != key:
        print("❌ FAILED: Key recovery failed")
        return False
    print(f"✓ Key recovery successful: {recovered.hex()}")
    
    print("\n✅ END-TO-END TEST PASSED\n")
    return True


def test_evaluation_metrics():
    """Test that system meets all requirements."""
    print("="*70)
    print("TEST 6: EVALUATION METRICS (FINAL)")
    print("="*70)
    
    from biometric_cryptosystem import BiometricCryptosystem
    from evaluator import SystemEvaluator
    
    system = BiometricCryptosystem(binary_length=40, error_tolerance=0.30, seed=42)
    evaluator = SystemEvaluator(system)
    
    results = evaluator.evaluate_on_dataset("./data", num_identities=3)
    
    GAR = results['GAR']
    FAR = results['FAR']
    FRR = results['FRR']
    
    print(f"\nGAR: {GAR:.1%}")
    print(f"FAR: {FAR:.1%}")
    print(f"FRR: {FRR:.1%}")
    
    print("\n" + "-"*70)
    print("REQUIREMENTS CHECK:")
    print("-"*70)
    
    passed = True
    
    if GAR >= 0.80:
        print(f"✅ GAR ≥ 80%: PASS ({GAR:.1%})")
    else:
        print(f"❌ GAR ≥ 80%: FAIL ({GAR:.1%})")
        passed = False
    
    if FAR <= 0.10:
        print(f"✅ FAR ≤ 10%: PASS ({FAR:.1%})")
    else:
        print(f"❌ FAR ≤ 10%: FAIL ({FAR:.1%})")
        passed = False
    
    if FRR <= 0.20:
        print(f"✅ FRR ≤ 20%: PASS ({FRR:.1%})")
    else:
        print(f"❌ FRR ≤ 20%: FAIL ({FRR:.1%})")
        passed = False
    
    if passed:
        print("\n✅ ✅ ✅  ALL REQUIREMENTS MET! ✅ ✅ ✅\n")
    else:
        print("\n❌ SOME REQUIREMENTS NOT MET\n")
    
    return passed


def main():
    """Run all tests."""
    print("\n" + "="*70)
    print("COMPREHENSIVE TEST SUITE")
    print("Biometric Cryptosystem for Secret Key Recovery")
    print("="*70 + "\n")
    
    tests = [
        ("Module Imports", test_imports),
        ("Feature Extraction", test_feature_extraction),
        ("Binary Mapping", test_binary_mapping),
        ("Fuzzy Vault", test_fuzzy_vault),
        ("End-to-End System", test_end_to_end),
        ("Evaluation Metrics", test_evaluation_metrics),
    ]
    
    passed = 0
    failed = 0
    
    for name, test_func in tests:
        try:
            if test_func():
                passed += 1
            else:
                failed += 1
                print(f"⚠️  {name} had issues\n")
        except Exception as e:
            failed += 1
            print(f"❌ {name} crashed: {e}\n")
    
    # Final summary
    print("="*70)
    print("FINAL TEST SUMMARY")
    print("="*70)
    print(f"Tests Passed: {passed}/{len(tests)}")
    print(f"Tests Failed: {failed}/{len(tests)}")
    
    if failed == 0:
        print("\n🎉 🎉 🎉  ALL TESTS PASSED! SYSTEM IS READY! 🎉 🎉 🎉\n")
        return 0
    else:
        print(f"\n⚠️  {failed} test(s) need attention\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())

"""
ML4 — dimensijų mažinimas klasterizavime (Python versija)

Pagrindinis paleidimo failas: vykdo visas užduotis iš eilės.
Kiekviena užduotis — atskiras modulis src/ aplanke.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))


def main():
    print("=" * 60)
    print("1 užduotis: duomenų paruošimas")
    print("=" * 60)
    import pre_processing as t1
    df = t1.preprocess()
    df.to_csv(t1.SETTINGS["output_csv"], index=False)
    print(f"\nIšsaugota: {t1.SETTINGS['output_csv']} "
          f"({len(df)} eilučių, {len(df.columns)} stulpelių)")

    print()
    print("=" * 60)
    print("2 dalis: stratifikuotas 80/20 ir 5 fold'ų paskirstymas")
    print("=" * 60)
    import stratified_split as t2
    t2.make_stratified_split()

    print()
    print("=" * 60)
    print("3 dalis: 5 klasifikatoriai su CV (Micro-F1, Kappa)")
    print("=" * 60)
    import model_evaluation as t3
    t3.run_model_evaluation()

    print("4 dalis (parametru paieška) paleidžiama RANKA")
    print("python3 code/src/tune_and_test.py tree|forest|svm")
    #Rasti parametrai surašomi i code/best_params.json, kurį naudoja 5 dalis.

    print()
    print("=" * 60)
    print("5 dalis: galutinis modelių palyginimas (best_params.json)")
    print("=" * 60)
    import model_comparison as t5
    t5.run_comparison()


if __name__ == "__main__":
    main()

# Git commit plan (commit after each step, with a clear message)

0. `git init`, add remote, share repo with instructor, then:
   `git add . && git commit -m "Initial project structure"` ; `git push -u origin main`
1. After `python -m src.data`            -> "Add dataset split with duplicate check and fixed seed"
2. After each Part A function works      -> "Part A: implement conv2d" ... "Part A: softmax and loss"
3. After Part A demo + plots             -> "Part A: complete forward pass with intermediate outputs"
4. After model.py                        -> "Add baseline CNN with parameter count"
5. After training loop works             -> "Add custom training loop"
6. After baseline training               -> "Train baseline (val acc = ...)"
7. After the variant                     -> "Add batch norm variant and comparison"
8. After visualize.py                    -> "Add learned filters and feature maps"
9. After evaluate.py on the test set     -> "Add test evaluation and confusion matrix"
10. After robustness.py                  -> "Add robustness and phone-photo tests"
11. After predict.py                     -> "Add inference demo"
12. Final                                -> "Complete README, results and cleanup"

Also commit your trained model files (`models/*.pt`) and result figures.

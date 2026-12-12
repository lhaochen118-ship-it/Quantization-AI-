# H-SDV-1 (W2-03/W2-04)
Prediction: at equal bytes, the per-head V-attention output error ratio SD/RTN ≈ √R(ρ₁) (white model). Heads with ρ₁ ≥ 0.68 show ≥20% lower error; heads with ρ₁ < 0.5 show no gain.
Falsified if: |log(measured/predicted)| > log 1.5 for >25% of heads, or no realistic head regime reaches ≥20%.
Controls: RTN per-token, per-channel, residual window, clipped EF, shuffled-token SD.

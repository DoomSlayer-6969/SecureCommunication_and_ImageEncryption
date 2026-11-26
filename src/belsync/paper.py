"""Numbers reported in Rahiman, Majidi, Khorashadizadeh, MTAP (2026) 85:680, as quoted in REPLICATION_WORKFLOW.md.

Only values the brief states are listed; anything else in the paper is not available to this replication.
"""
PAPER = {
    # section 4.1, eq 58 (T = 10 s)
    "J_LEG": 0.1661,
    "J_BEL": 0.226,
    "t_conv_LEG": 0.03,        # s, "about"
    "t_conv_BEL": 0.6,         # s, "about"
    "mse_reduction_claim_pct": 6.0,   # abstract / 4.1 (D1)
    "params_GAUSS": 15,               # "trainable parameters", Gaussian CRBENN (D3)
    "params_LEG": 6,                  # "trainable parameters", Legendre (D3)
    # image security (section 5)
    "entropy_plain": 6.9830,
    "entropy_cipher": 7.9973,
    "entropy_cipher_ref": 7.9972,     # competing method the paper compares against (D7)
    "corr_diag_table": -0.0002,       # Table 2 (D9)
    "corr_diag_text": 0.0002,         # text (D9)
    "npcr": 99.6628,                  # D4
    "uaci": 24.6310,                  # D4
    "psnr_key_sensitivity_max": 5.0,  # "PSNR between the two cipher images < 5 dB" (D6)
    "psnr_sp_approx": 8.0,            # Table 5, salt & pepper, "about 8 dB" (D5)
    "psnr_sp_ref41": (31.8, 21.5, 18.4),  # method [41], as reported by the paper (D5)
}

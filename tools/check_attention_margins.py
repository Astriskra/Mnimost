"""Print the analytical safe-context limit of the compiler's attention heads."""
from mnimost.attention import recency_monotonic_limit, recency_logit
from mnimost.compiler import (HEAD_DIM, ROPE_THETA, SMALL_RECENCY_PAIR, SMALL_RECENCY_AMP,
                              SMALL_COARSE_RECENCY_PAIR, SMALL_COARSE_RECENCY_AMP)
PAIRS = [(SMALL_RECENCY_PAIR, SMALL_RECENCY_AMP),
         (SMALL_COARSE_RECENCY_PAIR, SMALL_COARSE_RECENCY_AMP)]

def main() -> None:
    limit = recency_monotonic_limit(head_dim=HEAD_DIM, rope_theta=ROPE_THETA, recency_pairs=PAIRS)
    print(f"recency monotonic limit : {limit} tokens")
    for slots in (8, 12, 24, 44, 52):
        print(f"  S={slots:3d} slots/frame -> safe for ~{limit // slots:4d} cycles")
    A = 80.0
    content = 2 * A * A
    r0 = recency_logit(1, head_dim=HEAD_DIM, rope_theta=ROPE_THETA, recency_pairs=PAIRS)
    print(f"content match logit     : {content:.0f} (decoy parity-only: {content/2:.0f})")
    print(f"|R(1)|                  : {abs(r0):.0f}  (must stay << {content/2:.0f})")

if __name__ == "__main__":
    main()

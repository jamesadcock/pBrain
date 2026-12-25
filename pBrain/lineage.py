"""File identities for the pBrain relocation.

Each entry pairs the exact renamed file digest with its pre-move digest.
Only the existing frozen study uses these pairs. Data, checkpoints, raw
predictions and receipts always use their direct SHA-256 digests.
"""

SELECTION_SHA = "8fdbb841857173951ee9248aa4ea2b34e4d90fb793dcb00a67f4b48b2cb9d427"
RENAMED = {
    "pBrain/__init__.py": (
        "5f89d2dbafba0239fa4398a13d6a47be6f827dac81d0b16fdcd258e467c7d683",
        "bd791c30c420412edb71912870c34ab24e50234e90c0a29fb117a8fe5c6d1720",
    ),
    "pBrain/__main__.py": (
        "b3de80d753c64687598014f46c4aa7d33bd991e9dcd77ae62986624ef01c7b5b",
        "e033a642299ff346d2927902291b33780dbdcb505c5c5582d5d4878029f90e95",
    ),
    "pBrain/ablate.py": (
        "1fc341871a1f39166fc63505ec654510d84b735940914b3109493bed6b279b8c",
        "bb1ac1bb787c5372cda2006575b9aa2755249bc5237f415325c4e40ee233d1e5",
    ),
    "pBrain/ablate_repeat.py": (
        "fbd1fbc4f8a3e1d9e40c0ba28f02bc8ac0ec986b4c0d0a110e59f4ed601b562a",
        "d78edf5815856957302d957f9f3e79594a8dc90d2d63b77e5087c3caee6811a9",
    ),
    "pBrain/ablation_report.py": (
        "e4aa7ca287477f32cf4b75eddf08d75070e93ab2fbaf620e18e604643b145888",
        "a569d4456c4578df682eb64f5cd4b1856619a961e650d67fa363d182febec78a",
    ),
    "pBrain/bench.py": (
        "a4b11f7bcaf10522cc942c34cf404d2123caad592f14551edca578e78edf5313",
        "6fa826c24e021d28588f225979cf4f4391cfa6e16e34bf3a3891d49c9405fe03",
    ),
    "pBrain/common.py": (
        "e4422b965f7a59b26448af58b480dce7e3bc8682cdf3d76ca28630ac4524d88f",
        "32eef3b1f4e235666dfc1f3fc2bbce16d1efe955632ce6b7d6983ddb58960dfa",
    ),
    "pBrain/confirm.py": (
        "7bc45775563a27f5c3089ff5c6ecddc4b51e42005024392254895731519397cf",
        "f6cb4ae4d704decb140cb913e8cdd65c3d4fc75518f16aa0c5c21cd2ef2e2288",
    ),
    "pBrain/confirm_chart.py": (
        "c66a8d75501e0ad98a1a9bd580fe90e9e452bdb74a4ff68e28c8ee869671143f",
        "f3085777bd7ee388f22483c87f2d8ffca45ebeef85af3ed4267f44f125a38d6e",
    ),
    "pBrain/confirm_eval.py": (
        "731f1ecc7c41b8e47ce080a2eae2488f262c9ed9938f678067f395ce6b4ada8d",
        "59a253c247054240cd8d70ae4bb642d1b673127f99c1dd042b59c4f3a471b261",
    ),
    "pBrain/confirmed.py": (
        "f4690b411dfc362398665378fe615d61c8454f74bb4e8f053543ea1542ee6ce3",
        "538b9afd60b1b794fd0242b6521362e39a4ccdda04a5a2bc525e0ddf560ff46e",
    ),
    "pBrain/data.py": (
        "e34aa21d6fc6db740da40c04a6d7aa30c2bbf4a9e1cd09347f8177724b0b1185",
        "c1b8b7d7294b07848e97e57a394282d6dda948089ea065107881e9930e30dfdb",
    ),
    "pBrain/evidence.py": (
        "17e74eee1afec511352afad7fdf119510e2257a91fed37ed09336b6b48f91471",
        "c8bacbb20f85ba969881ca01fb4f674fbcdf6a8fd9bebbf86296b75fda4544d8",
    ),
    "pBrain/report.py": (
        "f2759e72ca60c1d4922216e49b411cf333bc19a9f32cebbd334ea1232e6dc7f9",
        "b8004370c5feceedd7487dc9460af382780c613dc5e3725bdc9679f55c2eff90",
    ),
    "pBrain/screen.py": (
        "c378fdf910dd04225417d37c12d24e3f5c06f0c42462ad207fffc672ae343553",
        "ab877d30882b45bfe40d25257b6087ce62a91637e6a5974f42b14c11de780ed4",
    ),
    "pBrain/suite.py": (
        "eed576788d4e637dba989317c59c85e505f78c9f2b91378075b09b4cbacc8ff5",
        "0d81f01d2aa0ac58b17b05968a13396f2f2b31a9ecb7fcdce6b2df45522292ac",
    ),
    "reports/control.md": (
        "bdf12d11b0b04dafc2cfd93d1838d65f79a500cf3190b026379d5c533dfd545f",
        "e7eabbb3d869243bed446830d089fc4b3d64b794f1a4b416ce8f6842793b18ba",
    ),
    "reports/conv_mqa.md": (
        "155c70b8cbc8cda6af682461e9cb341527e816e9b1255d03f8a4c5794c8cb058",
        "85a2acc3cfac29c45131129d5c2395fc4cee215cbfc3289db31768303192ff9b",
    ),
    "reports/hybrid.md": (
        "9106e9c8a9165858906deaf4812f295db4de605bf8ad0a4a98b7c04c50b1f5c7",
        "1d80184092cb171504a1cb52c93ef848e900853294d1928386431a9afe977c7c",
    ),
    "reports/mamba2.md": (
        "8d818a64028ce0eb9dc12cd3569241b454ccf7374612329ec652d8490747b4a2",
        "3d3a6e28d37aa5bfa73f9a24b7cc921191412045042941ab1e604aeb6eb03311",
    ),
    "reports/mqa.md": (
        "60b760827b881f932f6c11f37a07139f3cfc009a4ceeacb39f8edb59039837f0",
        "31914390ea46813fc0346bab764afd09d0d42efc7120e61795d2539cf69bce6d",
    ),
    "reports/smoke.md": (
        "bcbe2ba1acd7c73c3e8c35e6dc36218bb812aa69bd7d01e658d0a6027a0f0a4c",
        "be17611d6675c4f20b64033d6e6177e60957615dcaec3e20f49c1517351e5170",
    ),
    "runs/control-source/__init__.py": (
        "5f89d2dbafba0239fa4398a13d6a47be6f827dac81d0b16fdcd258e467c7d683",
        "bd791c30c420412edb71912870c34ab24e50234e90c0a29fb117a8fe5c6d1720",
    ),
    "runs/control-source/__main__.py": (
        "808867edff4dc7fbeac7d2a66e93292a2dcaea97ddfbd41e9e119ddc7cec4f4e",
        "af95a381de539b3fb04dda5f17b713f88c9268078570815b3001ee00caca8468",
    ),
    "runs/control-source/bench.py": (
        "80d0286f5284858b57e368e6911ee148ecfdf6545fbce56252f494cbbe9e29a7",
        "646dc41c3999eb4273404b51c87ad0ab9455bcf6bf66d5e198c0e4f43c690af4",
    ),
    "runs/control-source/common.py": (
        "52bc70341216336e8d1f28a71e1a9ff5fe8d256de1c5f919193f6c5f0c3a1594",
        "85ddc1c1c00c82371c5247b1de4e851914465492201272c181bccc4a52738750",
    ),
    "runs/control-source/data.py": (
        "e34aa21d6fc6db740da40c04a6d7aa30c2bbf4a9e1cd09347f8177724b0b1185",
        "c1b8b7d7294b07848e97e57a394282d6dda948089ea065107881e9930e30dfdb",
    ),
    "runs/control-source/report.py": (
        "f2759e72ca60c1d4922216e49b411cf333bc19a9f32cebbd334ea1232e6dc7f9",
        "b8004370c5feceedd7487dc9460af382780c613dc5e3725bdc9679f55c2eff90",
    ),
    "starter/DATA.md": (
        "cd9504cc99d9ee0fed024eb01b0f3ed97accd792934bd1c5560543b0a5a57672",
        "c3699be12930055264789ff8479482288d877b03e80e84108781ea67de0042af",
    ),
    "starter/score.py": (
        "be0a3a206913b6b9a0c0e21e7cea304b74b44fa3826f6ea9626aec0b3b1e14ad",
        "c78eea1e5ec6d32b9c6146324da33cafe5eb01265915339e2a9b1f53d858eb9d",
    ),
    "starter/test_make_data.py": (
        "35d3b8c52c34de365ccf4a22ed43434f10e1867e5594b6121c4b9223cdaa266c",
        "b60fe4d299ef0c9786c1c14980801eb4a0e912c75eec968ca876f2f2c5072e47",
    ),
}

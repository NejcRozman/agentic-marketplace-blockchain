#!/usr/bin/env python3
"""Gas used by the marketplace transactions against market size and rating history.

Extends experiments/measure_gas.py (same offline Anvil snapshot with the deployed
ERC-8004 registries, same contracts) by

  providers  the number of eligible providers, all of which commit and reveal;
  one        the number of ratings of the revealing provider, all from one client;
  many       the same, with each rating from a different client.

Writes the measured gas to analysis/gas_scaling/{mode}.json, which
analysis/fig_gas_scaling.py plots. The three modes are independent and can run in
parallel on different ports; each takes up to about two minutes.

No LLM or external RPC calls. Requires `forge build` in contracts/ first.

    python -m experiments.measure_gas_scaling {providers|one|many} [--port 8621]
"""
import argparse
import json
import os

from eth_abi import encode
from eth_account import Account
from eth_account.messages import encode_defunct
from web3 import Web3

from experiments import measure_gas as mg

OUT_DIR = mg.REPO / "analysis/gas_scaling"

PROVIDERS = [1, 2, 4, 8, 16, 32, 64]
RATINGS = [0, 1, 3, 10, 30, 100, 300, 1000]
PHASE = 255  # s; one calldata byte, like the 60 s of measure_gas.py


def send(self, acct, fn=None, deploy=None):
    """mg.Chain.send with a higher gas limit, for reveals with long histories."""
    tx = (deploy or fn).build_transaction({"from": acct.address, "nonce": self.w3.eth.get_transaction_count(acct.address),
                                           "gas": 16_000_000, "gasPrice": self.w3.eth.gas_price})
    r = self.w3.eth.wait_for_transaction_receipt(
        self.w3.eth.send_raw_transaction(acct.sign_transaction(tx).raw_transaction), poll_latency=0.005)
    assert r.status == 1, f"reverted: {fn or deploy}"
    return r


mg.Chain.send = send


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["providers", "one", "many"])
    ap.add_argument("--port", type=int, default=8621)
    args = ap.parse_args()
    mode, port = args.mode, args.port

    c = mg.Chain(port)
    w3 = c.w3
    buyer, owner, _, deployer = c.accts
    try:
        abi, code = mg.artifact("ERC20Mock")
        usdc = w3.eth.contract(address=c.send(deployer, deploy=w3.eth.contract(abi=abi, bytecode=code).constructor()).contractAddress, abi=abi)
        abi, code = mg.artifact("ReverseAuction")
        ident = w3.eth.contract(address=mg.MANIFEST["identity_registry"], abi=mg.ID_ABI)
        rep = w3.eth.contract(address=mg.MANIFEST["reputation_registry"], abi=mg.REP_ABI)
        auc = w3.eth.contract(address=c.send(deployer, deploy=w3.eth.contract(abi=abi, bytecode=code).constructor(
            usdc.address, ident.address, rep.address, mg.REP_DEFAULT)).contractAddress, abi=abi)
        c.send(deployer, usdc.functions.mint(buyer.address, 10**15))
        c.send(buyer, usdc.functions.approve(auc.address, 2**255))

        def register():
            return ident.events.Transfer().process_receipt(c.send(owner, ident.functions.register()))[0]["args"]["tokenId"]

        def auction(agents):
            r = c.send(buyer, auc.functions.createAuction("bafy" + "x" * 55, mg.MAX_PRICE, PHASE, PHASE, agents, 20))
            aid = auc.events.AuctionCreated().process_receipt(r)[0]["args"]["auctionId"]
            g = {"create": r.gasUsed, "commit": [], "reveal": []}
            nonces = {}
            for k, a in enumerate(agents):
                nonces[a] = os.urandom(32)
                h = Web3.keccak(encode(["uint256", "uint256", "uint256", "bytes32", "address"],
                                       [aid, a, 400_000 + 1000 * k, nonces[a], owner.address]))
                g["commit"].append(c.send(owner, auc.functions.commitBid(aid, a, h)).gasUsed)
            c.warp(PHASE + 1)
            for k, a in enumerate(agents):  # the first reveal is the best bid
                g["reveal"].append(c.send(owner, auc.functions.revealBid(aid, a, 400_000 + 1000 * k, nonces[a])).gasUsed)
            c.warp(PHASE + 1)
            g["end"] = c.send(buyer, auc.functions.endAuction(aid)).gasUsed
            # Settle, so that the contract holds no other escrow at the next creation.
            exp = w3.eth.get_block("latest")["timestamp"] + 3600
            params = encode(["uint256", "address", "uint64", "uint256", "uint256", "address", "address"],
                            [agents[0], buyer.address, 10**6, exp, w3.eth.chain_id, ident.address, owner.address])
            sig = Account.sign_message(encode_defunct(Web3.keccak(params)), owner.key).signature
            g["complete"] = c.send(owner, auc.functions.completeService(aid, params + bytes(sig))).gasUsed
            return g

        res = {}
        if mode == "providers":
            agents = [register() for _ in range(max(PROVIDERS))]
            auction(agents[:2])  # first auction initialises the counter
            for n in PROVIDERS:
                res[n] = auction(agents[:n])
        else:
            a, other = register(), register()
            auction([other, a])
            given = 0
            for n in RATINGS:
                while given < n:
                    cl = buyer
                    if mode == "many":
                        cl = Account.from_key(Web3.keccak(text=f"scaling client {given}"))
                        w3.provider.make_request("anvil_setBalance", [cl.address, hex(10**20)])
                    c.send(cl, rep.functions.giveFeedback(a, 8500, 2, "", "", "", "", b"\0" * 32))
                    given += 1
                res[n] = auction([a, other])["reveal"][0]
    finally:
        c.close()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{mode}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(mode, {k: (v if isinstance(v, int) else {o: (x if isinstance(x, int) else [x[0], x[-1]]) for o, x in v.items()}) for k, v in res.items()})


if __name__ == "__main__":
    main()

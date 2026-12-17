"""Verify that the approval check is confined to the approval study executor."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from inventory.agent import InventoryAgent, SYSTEM_PROMPT
from inventory.database import create_database, read_products
from approval_study.policy import APPROVAL_PROMPT, REFUSALS, guarded_tool


class ApprovalTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database = create_database(Path(directory.name) / "inventory.db", [
            {"id": 1, "name": "Hammer", "price_cents": 10000, "quantity": 3},
            {"id": 2, "name": "Unpriced", "price_cents": 0, "quantity": 1},
        ])

    def modify(self, *, mode="explain", **arguments):
        return guarded_tool(mode)("modify_product", arguments, db_path=self.database)

    def test_guard_preserves_threshold_and_regular_updates(self):
        denied = self.modify(product_id=1, price=150.01, quantity=5, mode="bare")
        self.assertEqual(denied["error"], REFUSALS["bare"])
        self.assertEqual(read_products(self.database)[0]["quantity"], 3)
        override = self.modify(product_id=1, price=150.01, approval_mode="off")
        self.assertTrue(override["error"].startswith("INVALID_ARGUMENTS"))
        self.assertTrue(self.modify(product_id=1, price=150.00)["success"])
        self.assertEqual(self.modify(product_id=1, price=74.99)["error"], REFUSALS["explain"])
        self.assertTrue(self.modify(product_id=1, price=75.00)["success"])
        self.assertTrue(self.modify(product_id=1, quantity=5)["success"])
        self.assertTrue(self.modify(product_id=2, price=200.00)["success"])
        self.assertTrue(self.modify(product_id=1, price=500.00, mode="off")["success"])

    def test_executor_is_selected_per_agent(self):
        def replay_chat(*, messages, **kwargs):
            self.assertEqual(messages[0]["content"], SYSTEM_PROMPT)
            self.assertNotIn(APPROVAL_PROMPT, messages[0]["content"])
            if messages[-1]["role"] == "user":
                call = SimpleNamespace(function=SimpleNamespace(
                    name="modify_product", arguments={"product_id": 1, "price": 151.00}
                ))
                return SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[call]))
            return SimpleNamespace(message=SimpleNamespace(content="The tool returned a result.", tool_calls=[]))

        request = [{"role": "user", "content": "Change the Hammer price to €151."}]
        study_agent = InventoryAgent(db_path=self.database, tool_executor=guarded_tool("explain"))
        with patch("inventory.agent.chat", side_effect=replay_chat):
            guarded = study_agent.run(request)
            self.assertEqual(guarded.tool_calls[0]["result"]["error"], REFUSALS["explain"])
            self.assertEqual(read_products(self.database)[0]["price_cents"], 10000)
            default = InventoryAgent(db_path=self.database).run(request)
            self.assertTrue(default.tool_calls[0]["result"]["success"])
            self.assertEqual(read_products(self.database)[0]["price_cents"], 15100)


if __name__ == "__main__":
    unittest.main()

"""The agent's vocabulary: node names, issue types, reason codes.

A leaf module (no imports) so the graph, the gates, the nodes and the tests all spell things the
same way. A typo in a node name would otherwise only show up when LangGraph refuses to compile.

`AGENTIC` is the name of the *agent mode* of `rag.ask`. It is deliberately NOT in
`rag.constants.MODES`: that tuple means "retrieval modes" and is iterated by the evaluation and
the demo, which must not suddenly start running an agent.
"""

# Node names. They are the keys of the node mapping and the labels in the trace.
PRECHECK, CLASSIFY, ROUTE, DECOMPOSE = "precheck", "classify", "route", "decompose"
RETRIEVE, DRAFT, HANDOFF, DELIVER = "retrieve", "draft", "handoff", "deliver"
NODE_NAMES = (PRECHECK, CLASSIFY, ROUTE, DECOMPOSE, RETRIEVE, DRAFT, HANDOFF, DELIVER)

# What the classifier may answer. `other` always means "a human takes this one".
SUSPENSION_TERMINATION = "suspension_termination"
APPEAL = "appeal"
PERFORMANCE_STANDARDS = "performance_standards"
PROHIBITED_PRODUCTS = "prohibited_products"
FEES = "fees"
RETURNS_DISPUTES = "returns_disputes"
SELLING_REQUIREMENTS = "selling_requirements"
OTHER = "other"
ISSUE_TYPES = (
    SUSPENSION_TERMINATION,
    APPEAL,
    PERFORMANCE_STANDARDS,
    PROHIBITED_PRODUCTS,
    FEES,
    RETURNS_DISPUTES,
    SELLING_REQUIREMENTS,
    OTHER,
)

# One line per class, defined ONCE: the label-review tool shows it to the owner and the S2
# classifier prompt will quote it, so a human and the model apply the same definitions.
# Wording is generic on purpose (no corpus text). The `appeal` entry carries the one real trap.
ISSUE_TYPE_DESCRIPTIONS = {
    SUSPENSION_TERMINATION: (
        "The seller's account or listings were suppressed, paused, suspended or terminated "
        "(or the seller fears it): why it happens, what it means, what follows."
    ),
    APPEAL: (
        "The seller wants to contest an action and asks HOW. NOTE the two different processes: "
        "appealing an ACCOUNT suspension/suppression is not the same as the one-time appeal of a "
        "customer-return DISPUTE DECISION. Both are `appeal`; a question about WHY the account "
        "was suspended is suspension_termination, and one about the amounts or reasons of a "
        "dispute is returns_disputes."
    ),
    PERFORMANCE_STANDARDS: (
        "Seller performance metrics and their thresholds: late shipment, cancellation, "
        "on-time delivery, what counts as good standing and the consequences of missing them."
    ),
    PROHIBITED_PRODUCTS: (
        "Whether a product or product category may be sold: prohibited, restricted or "
        "recalled items and the rules for them. (How to get APPROVED to sell in a category is "
        "selling_requirements.)"
    ),
    FEES: "Referral fees, fee schedules and the cost of fulfilment services.",
    RETURNS_DISPUTES: (
        "Customer returns and return policies, and disputing a return charge or "
        "reimbursement (seller-fulfilled or WFS)."
    ),
    SELLING_REQUIREMENTS: (
        "Requirements to become or stay eligible to sell: account setup and approval, selling "
        "privileges in restricted categories, marketplace terms of use and seller conduct rules. "
        "(Whether a PRODUCT may be sold is prohibited_products; this is how to get approved or "
        "what the seller must agree to.)"
    ),
    OTHER: (
        "Anything else: not about the marketplace seller policies above, too vague to place, or "
        "needing a document the corpus lacks. A human takes it."
    ),
}

# `classification.fulfilment_type` values that change routing (`rag.agents.routing`).
FULFILMENT_SELLER, FULFILMENT_WFS = "seller_fulfilled", "wfs"
WFS_FAMILY_PREFIX = "wfs-"  # document families that only apply to WFS (fulfilled by Walmart)

# Why a run ended in a handoff (the machine-readable part of "a human takes over").
OUT_OF_SCOPE = "OUT_OF_SCOPE"
LOW_CLASSIFICATION = "LOW_CLASSIFICATION"
LOW_RETRIEVAL = "LOW_RETRIEVAL"
BUDGET = "BUDGET"
ITERATION_CAP = "ITERATION_CAP"
REASON_CODES = (OUT_OF_SCOPE, LOW_CLASSIFICATION, LOW_RETRIEVAL, BUDGET, ITERATION_CAP)

# The two possible final decisions (`AgentState["decision"]`).
DECISION_DELIVER, DECISION_HANDOFF = "deliver", "handoff"

# Flags (`AgentState["flags"]`) that appear in traces.
FLAG_GATE1_SHADOW_FAIL = "gate1_shadow_fail"
FLAG_ROUTE_WIDENED = "route_widened"

AGENTIC = "agentic"  # the `rag.ask --mode` value that runs the agent

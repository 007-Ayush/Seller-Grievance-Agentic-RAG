(seller-grievance-agentic-rag) a0g176r@m-h75qy1xw25 seller-grievance-agentic-rag % uv run python -m rag.ask "My account was suspended for late shipments. What can I do?" --mode hybrid
uv run python -m rag.ask "My account was suspended for late shipments. What can I do?" --mode basic
uv run python -m rag.ask "A customer return dispute was decided against me. How long do I have to appeal?" --mode hybrid
uv run python -m rag.ask "A customer return dispute was decided against me. How long do I have to appeal?" --mode basic
Decision support only. Check the cited sources.

Retrieved 8 chunks:
  C1  Suppression, pause, suspension and termination policy > Frequently asked questions
  C2  Appeal an account suspension or suppression > Additional guidelines
  C3  Seller Performance Standards: Overview > Frequently asked questions
  C4  Appeal an account suspension or suppression > Frequently asked questions
  C5  Seller Performance Standards: Overview > Frequently asked questions
  C6  Appeal an account suspension or suppression > What is the policy?
  C7  Seller Performance Standards: Overview > What is the policy?
  C8  Appeal an account suspension or suppression > Additional guidelines > Step 3 – Submit

Summary
  An account can be appealed if suspended, and the appeal must include a business plan of action. Late shipments can affect performance metrics, and appeals must be submitted within the timeframe specified.

Claims
1. An account can be appealed if suspended, and the appeal must include a business plan of action.
   [1] Seller Performance Standards: Overview > Frequently asked questions > Q: Can I appeal a suspension or suppression? (updated 2026-12-21)
   [2] Appeal an account suspension or suppression > What is the policy? (updated 2025-12-09)
   [3] Appeal an account suspension or suppression > Additional guidelines > Step 3 – Submit (updated 2025-12-09)
   quote: "If your account is suspended or suppressed and it's appealable, then you must demonstrate a commitment to improving your performance. You can submit an appeal with a business plan of action for your selling privileges to be reinstated."
2. Late shipments can affect performance metrics, such as the Late Shipment Rate.
   [4] Seller Performance Standards: Overview > Frequently asked questions > Q: How do multi-box shipments affect my performance metrics? (updated 2026-12-21)
   [5] Seller Performance Standards: Overview > What is the policy? (updated 2026-12-21)
   quote: "Late Shipment Rate: The rate of orders shipped after the Expected Ship Date. Seller standard: Maintain a rate of 5% or below."
   ! quote not found in cited source
3. Appeals are handled and responded to in the order in which they’re received.
   [2] Appeal an account suspension or suppression > What is the policy? (updated 2025-12-09)
   [3] Appeal an account suspension or suppression > Additional guidelines > Step 3 – Submit (updated 2025-12-09)
   quote: "Appeals are handled and responded to in the order in which they’re received."

Not covered
  (none)

Missing information
  - What is the current Late Shipment Rate for your account?
  - When did the late shipments occur?

mode hybrid | model qwen2.5:7b | tokens 1435 in / 313 out | 20.1s | cache miss | claims verified 2/3
Decision support only. Check the cited sources.

Retrieved 5 chunks:
  C1  Suppression, pause, suspension and termination policy
  C2  Appeal an account suspension or suppression
  C3  Seller Performance Standards: Overview
  C4  Appeal an account suspension or suppression
  C5  Seller Performance Standards: Overview

Summary
  An account suspended for late shipments can be appealed with a business plan of action, but not all suspensions are appealable. The seller must review performance metrics and create a plan to address the issue.

Claims
1. If your account is suspended and it's appealable, you can submit an appeal with a business plan of action.
   [1] Appeal an account suspension or suppression (updated 2025-12-09)
   [2] Seller Performance Standards: Overview (updated 2026-12-21)
   quote: "If your account is suspended and it's appealable, then you must demonstrate a commitment to improving your performance. You can submit an appeal with a business plan of action for your selling privileges to be reinstated."
   ! quote not found in cited source
2. Not all suspensions are appealable; terminations cannot be appealed.
   [3] Suppression, pause, suspension and termination policy (updated 2026-10-02)
   [1] Appeal an account suspension or suppression (updated 2025-12-09)
   quote: "Terminated selling privileges cannot be appealed."

Not covered
  (none)

Missing information
  - What specific performance metrics were not met?
  - On what date was the account suspended?

mode basic | model qwen2.5:7b | tokens 1934 in / 231 out | 13.8s | cache miss | claims verified 1/2
Decision support only. Check the cited sources.

Retrieved 8 chunks:
  C1  Dispute a customer return in Seller Center > Frequently asked questions
  C2  Dispute a customer return in Seller Center > Overview
  C3  Dispute a customer return in Seller Center > Frequently asked questions
  C4  Dispute a customer return in Seller Center > File a dispute > Step 3 – Upload documentation
  C5  Seller-fulfilled returns policy > Frequently asked questions
  C6  Appeal a dispute decision > Frequently asked questions
  C7  Dispute a customer return in Seller Center > Overview
  C8  WFS customer returns reimbursement and dispute processes > Dispute process and timelines

Summary
  You can appeal the decision within 30 days of receiving the denial, and the appeal must be submitted through the Seller Center.

Claims
1. You can appeal the decision if you are not satisfied with the resolution.
   [1] Dispute a customer return in Seller Center > Frequently asked questions > Q: If my dispute is denied, can I appeal the decision? (updated 2025-09-10)
   quote: "If you're not satisfied with the resolution of your dispute provided by Walmart, you can submit an appeal."
2. The appeal must be submitted within 30 days of receiving the denial.
   [1] Dispute a customer return in Seller Center > Frequently asked questions > Q: If my dispute is denied, can I appeal the decision? (updated 2025-09-10)
   quote: "it must be submitted within 30 days of receiving the denial or decision."
3. You can submit an appeal by contacting Support through the Help button in the Seller Center.
   [2] Appeal a dispute decision > Frequently asked questions > Q: How do I submit an appeal? (updated 2026-03-05)
   quote: "To submit an appeal, select the Help button in the Seller Center menu bar to contact Support."

Not covered
  (none)

Missing information
  - What was the date you received the denial or decision?

mode hybrid | model qwen2.5:7b | tokens 1429 in / 237 out | 11.7s | cache miss | claims verified 3/3
Decision support only. Check the cited sources.

Retrieved 5 chunks:
  C1  Dispute a customer return in Seller Center
  C2  Appeal a dispute decision
  C3  Dispute a customer return in Seller Center
  C4  WFS customer returns reimbursement and dispute processes
  C5  WFS customer returns reimbursement and dispute processes

Summary
  You can appeal the decision within 30 days of receiving the denial, but you can only appeal once. There are no other time limits for appealing the decision.

Claims
1. You can only appeal a dispute decision once.
   [1] Appeal a dispute decision (updated 2026-03-05)
   quote: "You may only appeal a dispute decision once"
2. The appeal must be submitted within 30 days of receiving the initial denial or decision.
   [1] Appeal a dispute decision (updated 2026-03-05)
   quote: "it must be submitted within 30 days of receiving the initial denial or decision"

Not covered
  (none)

Missing information
  - On what date did you receive the denial or decision?

mode basic | model qwen2.5:7b | tokens 2206 in / 172 out | 12.9s | cache miss | claims verified 2/2
(seller-grievance-agentic-rag) a0g176r@m-h75qy1xw25 seller-grievance-agentic-rag % 
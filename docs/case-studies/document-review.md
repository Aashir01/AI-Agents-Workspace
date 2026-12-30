# Invoice and contract review that knows when to stop

## The problem

An accounts-payable clerk checks every invoice against the purchase order, the vendor master and the
approval policy. A legal assistant reads every contract looking for the same handful of bad clauses. Most
documents are fine. The expensive ones are the few that are not: a changed bank account, an invoice whose
lines don't add up, a vendor contract with uncapped liability.

## What was built

`doc_workflows` reads a document (text, PDF, email, or a scan through Claude vision), works out what kind
it is, and extracts it into a typed schema with structured outputs. Then plain Python rules check it.
The model reads. Code does the arithmetic and policy.

Running `python -m doc_workflows` on the sample inbox gives:

```
contract_cloudhost_msa.txt   contract      review  critical  UNCAPPED_LIABILITY, ONE_SIDED_INDEMNITY, UNILATERAL_PRICE, GOVERNING_LAW, AUTO_RENEWAL, PAYMENT_TERMS
contract_dataco_nda.txt      contract      auto    none
invoice_acme_1042.txt        invoice       auto    low       CONTROLLER_APPROVAL
invoice_brightlight_88.txt   invoice       review  high      LINE_MATH, UNKNOWN_VENDOR, NO_PO, DUE_DATE, CONTROLLER_APPROVAL
offer_letter_jordan.txt      offer_letter  review  critical  GOV_ID, SALARY_BAND, AT_WILL, BACKGROUND_CHECK, CIIA
```

Two documents go straight through. Three go to a person, each with the reasons attached and a drafted
reply (a vendor query, a redline memo, a corrected offer letter). The Brightlight invoice is flagged
because its line items don't sum to the stated total, which is a check a model is bad at and a few lines
of Python get right every time.

Anything routed to review lands in the shared approval queue, so it shows up in the operations dashboard
next to SDR emails and support handoffs. Decisions need an admin key.

## Safety around uploads

The upload endpoint accepts `.txt`, `.md`, `.pdf` and `.eml` only, caps files at 20 MB, writes them to a
temporary directory and requires an API key once keys are configured. PII is redacted from everything the
pipeline stores or drafts.

## How it was tested

Nine eval cases in `agent_evals/data/docs.jsonl` assert the document type, the routing decision and the
exact rule codes for each sample, including documents that must not be flagged. A rule that starts
firing on a clean NDA fails the suite the same way a missed bank-account change does.

## What is not proven yet

The samples are synthetic and few. Before using this on a real inbox, run it on 50 or so of that
company's own past documents where the right answer is already known, and tune the rules from there.

//! DRAT proof output.
//!
//! When a solver says UNSAT you have to take its word for it, unless it
//! writes a proof. A DRAT proof lists every clause the solver learnt (each
//! must follow from the formula and earlier lemmas by unit propagation) and
//! every clause it deleted, ending with the empty clause. `drat::check`
//! replays one.

use crate::lit::Lit;
use std::cell::RefCell;
use std::io::{self, Write};
use std::rc::Rc;

/// Writes text DRAT: `1 -2 0` adds a lemma, `d 1 -2 0` deletes a clause.
pub struct ProofWriter {
    out: Box<dyn Write>,
    pub lemmas: u64,
    pub deletions: u64,
    error: Option<io::Error>,
}

impl ProofWriter {
    pub fn new(out: Box<dyn Write>) -> ProofWriter {
        ProofWriter { out, lemmas: 0, deletions: 0, error: None }
    }

    pub fn add(&mut self, lits: &[Lit]) {
        self.lemmas += 1;
        self.line("", lits);
    }

    pub fn delete(&mut self, lits: &[Lit]) {
        self.deletions += 1;
        self.line("d ", lits);
    }

    fn line(&mut self, prefix: &str, lits: &[Lit]) {
        if self.error.is_some() {
            return;
        }
        let mut s = String::with_capacity(prefix.len() + lits.len() * 6 + 2);
        s.push_str(prefix);
        for l in lits {
            s.push_str(&l.to_dimacs().to_string());
            s.push(' ');
        }
        s.push_str("0\n");
        if let Err(e) = self.out.write_all(s.as_bytes()) {
            self.error = Some(e);
        }
    }

    /// Flushes and reports the first write error, if any.
    pub fn finish(&mut self) -> io::Result<()> {
        if let Some(e) = self.error.take() {
            return Err(e);
        }
        self.out.flush()
    }
}

/// An in-memory sink that can be read back after the solver is done with it.
#[derive(Clone, Default)]
pub struct SharedBuf(pub Rc<RefCell<Vec<u8>>>);

impl SharedBuf {
    pub fn new() -> SharedBuf {
        SharedBuf::default()
    }

    pub fn contents(&self) -> String {
        String::from_utf8_lossy(&self.0.borrow()).into_owned()
    }
}

impl Write for SharedBuf {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.borrow_mut().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Broken;

    impl Write for Broken {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::Error::other("disk full"))
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn writes_text_drat() {
        let buf = SharedBuf::new();
        let mut w = ProofWriter::new(Box::new(buf.clone()));
        w.add(&[Lit::pos(0), Lit::neg(2)]);
        w.delete(&[Lit::neg(1)]);
        w.add(&[]);
        w.finish().unwrap();
        assert_eq!(buf.contents(), "1 -3 0\nd -2 0\n0\n");
        assert_eq!((w.lemmas, w.deletions), (2, 1));
        let mut b = buf.clone();
        b.flush().unwrap();
    }

    #[test]
    fn remembers_the_first_error() {
        let mut w = ProofWriter::new(Box::new(Broken));
        w.add(&[Lit::pos(0)]);
        w.add(&[Lit::pos(1)]);
        assert_eq!(w.finish().unwrap_err().to_string(), "disk full");
        assert!(w.finish().is_ok());
    }
}

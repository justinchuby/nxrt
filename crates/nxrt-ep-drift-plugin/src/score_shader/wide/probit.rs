use std::{convert::Infallible, fmt::Write};

use nxrt_ir::ml_probit::{self, Binary, Unary};

use super::{add, divide, logarithm, multiply, subtract, words};
use crate::region::word_cast_shader::SQRT_BINARY64;

struct Shader {
    source: String,
    next: usize,
}

impl Shader {
    fn variable(&mut self, dtype: &str) -> String {
        let name = format!("probit_{}", self.next);
        self.next += 1;
        writeln!(self.source, "{dtype} {name};").unwrap();
        name
    }

    fn emit(&mut self, statement: &str) {
        self.source.push_str(statement);
        self.source.push('\n');
    }
}

impl ml_probit::Builder<f64> for Shader {
    type Value = String;
    type Error = Infallible;

    fn constant(&mut self, value: f64) -> Result<String, Infallible> {
        let output = self.variable("int4");
        self.emit(&format!("{output} = {};", words(value)));
        Ok(output)
    }

    fn unary(&mut self, op: Unary, input: &String) -> Result<String, Infallible> {
        let output = self.variable("int4");
        self.emit(&match op {
            Unary::Log => logarithm::shader(input, &output),
            Unary::Sqrt => {
                format!("{{ int4 words = {input}; {SQRT_BINARY64}\n{output} = words; }}")
            }
        });
        Ok(output)
    }

    fn binary(&mut self, op: Binary, left: &String, right: &String) -> Result<String, Infallible> {
        let output = self.variable(if matches!(op, Binary::Less | Binary::Equal) {
            "bool"
        } else {
            "int4"
        });
        self.emit(&match op {
            Binary::Add => add(&output, left, right),
            Binary::Sub => subtract(&output, left, right),
            Binary::Mul => multiply(&output, left, right),
            Binary::Div => divide(&output, left, right),
            Binary::Less => format!("{output} = NXRT_F64_LESS({left}, {right});"),
            Binary::Equal => format!("{output} = NXRT_F64_EQUAL({left}, {right});"),
        });
        Ok(output)
    }

    fn select(
        &mut self,
        condition: &String,
        yes: &String,
        no: &String,
    ) -> Result<String, Infallible> {
        let output = self.variable("int4");
        self.emit(&format!("{output} = {condition} ? {yes} : {no};"));
        Ok(output)
    }
}

pub(crate) fn in_place(slot: &str) -> String {
    let mut shader = Shader {
        source: "{\n".into(),
        next: 0,
    };
    let output =
        ml_probit::lower_wide(&mut shader, &slot.to_owned()).unwrap_or_else(|error| match error {});
    shader.emit(&format!("{slot} = {output};\n}}"));
    shader.source
}

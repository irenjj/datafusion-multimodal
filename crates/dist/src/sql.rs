// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::VecDeque;
use std::str::{Chars, FromStr};
use std::sync::Arc;

use datafusion::common::{
    DataFusionError, Result, not_impl_err, plan_datafusion_err, plan_err,
};
use datafusion::dataframe::DataFrame;
use datafusion::execution::context::SQLOptions;
use datafusion::functions_nested::make_array::make_array_udf;
use datafusion::logical_expr::registry::FunctionRegistry;
use datafusion::prelude::SessionContext;
use datafusion::sql::parser::{DFParserBuilder, Statement};
use datafusion::sql::sqlparser::{
    dialect::{Dialect, MySqlDialect, SparkSqlDialect},
    parser::ParserError,
    tokenizer::{Token, TokenWithSpan, Tokenizer},
};
use serde::Deserialize;

pub(crate) mod array_predicate;

/// Input syntax and expression rules for a distributed SQL query.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum InputDialect {
    /// The existing ANSI-oriented DataFusion SQL path.
    #[default]
    Ansi,
    /// Spark SQL quoting and Lake Search's Spark array predicates.
    Spark,
    /// StarRocks SQL quoting and Lake Search's StarRocks expressions.
    StarRocks,
}

impl FromStr for InputDialect {
    type Err = DataFusionError;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "ansi" => Ok(Self::Ansi),
            "spark" => Ok(Self::Spark),
            "starrocks" => Ok(Self::StarRocks),
            _ => plan_err!("--input-dialect must be ansi, spark, or starrocks"),
        }
    }
}

impl std::fmt::Display for InputDialect {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Ansi => "ansi",
            Self::Spark => "spark",
            Self::StarRocks => "starrocks",
        })
    }
}

/// Plan a single SQL statement without changing the caller's session dialect or UDFs.
/// `options` applies the same plan checks as [`SessionContext::sql_with_options`].
pub async fn sql_with_input_dialect(
    ctx: &SessionContext,
    sql: &str,
    dialect: InputDialect,
    options: SQLOptions,
) -> Result<DataFrame> {
    if dialect == InputDialect::Ansi {
        return ctx.sql_with_options(sql, options).await;
    }

    let mut state = ctx.state();
    let recursion_limit = state.config().options().sql_parser.recursion_limit.get();
    let spark = dialect == InputDialect::Spark;
    for function in array_predicate::functions(spark) {
        state.register_udf(function)?;
    }
    if spark {
        state.register_udf(Arc::new(
            make_array_udf().as_ref().clone().with_aliases(["array"]),
        ))?;
    }
    let mut statements = parse_compatible_sql(sql, recursion_limit, spark)?;
    if statements.len() > 1 {
        return not_impl_err!(
            "The context currently only supports a single SQL statement"
        );
    }
    let statement = statements.pop_front().ok_or_else(|| {
        plan_datafusion_err!("No SQL statements were provided in the query string")
    })?;
    let plan = state.statement_to_plan(statement).await?;
    options.verify_plan(&plan)?;
    ctx.execute_logical_plan(plan).await
}

// sqlparser's Spark grammar recognizes backticks but its tokenizer does not
// enable backslash escapes in strings. Keep escapes until literal tokens have
// been recognized, then decode their values before building the AST.
#[derive(Debug)]
struct SparkStringLexer;

impl Dialect for SparkStringLexer {
    fn is_identifier_start(&self, ch: char) -> bool {
        SparkSqlDialect.is_identifier_start(ch)
    }

    fn is_identifier_part(&self, ch: char) -> bool {
        SparkSqlDialect.is_identifier_part(ch)
    }

    fn is_delimited_identifier_start(&self, ch: char) -> bool {
        SparkSqlDialect.is_delimited_identifier_start(ch)
    }

    fn supports_nested_comments(&self) -> bool {
        SparkSqlDialect.supports_nested_comments()
    }

    fn supports_string_literal_backslash_escape(&self) -> bool {
        true
    }
}

fn parse_compatible_sql(
    sql: &str,
    recursion_limit: usize,
    spark: bool,
) -> Result<VecDeque<Statement>> {
    let mysql = MySqlDialect {};
    let (lexer, grammar): (&dyn Dialect, &dyn Dialect) = if spark {
        (&SparkStringLexer, &SparkSqlDialect)
    } else {
        (&mysql, &mysql)
    };
    let tokens = Tokenizer::new(lexer, sql)
        .with_unescape(false)
        .tokenize_with_location()
        .map_err(ParserError::from)?;
    let mut normalized: Vec<TokenWithSpan> = Vec::with_capacity(tokens.len());
    let mut previous_literal = None::<usize>;
    for mut token in tokens {
        let literal = match &mut token.token {
            Token::SingleQuotedString(value) => Some((value, '\'')),
            Token::DoubleQuotedString(value) => Some((value, '"')),
            Token::Word(word) if word.quote_style == Some('`') => {
                // Spark unescapes doubled backticks. StarRocks removes all
                // backticks from the identifier in its AST builder.
                word.value = word.value.replace("``", if spark { "`" } else { "" });
                None
            }
            _ => None,
        };
        if let Some((value, delimiter)) = literal {
            *value = decode_string(value, delimiter, spark)?;
            if spark {
                if let Some(index) = previous_literal {
                    let previous = &mut normalized[index];
                    if let Token::SingleQuotedString(s) | Token::DoubleQuotedString(s) =
                        &mut previous.token
                    {
                        s.push_str(value);
                        previous.span.end = token.span.end;
                        continue;
                    }
                }
                previous_literal = Some(normalized.len());
            }
        } else if !matches!(token.token, Token::Whitespace(_)) {
            previous_literal = None;
        }
        normalized.push(token);
    }
    DFParserBuilder::new(normalized)
        .with_dialect(grammar)
        .with_recursion_limit(recursion_limit)
        .build()?
        .parse_statements()
}

fn decode_string(value: &str, delimiter: char, spark: bool) -> Result<String> {
    let mut decoded = String::with_capacity(value.len());
    let mut chars = value.chars();
    while let Some(ch) = chars.next() {
        if ch == delimiter {
            // A pair of unescaped quote delimiters joins adjacent Spark literals.
            chars.next();
            if !spark {
                decoded.push(delimiter);
            }
        } else if ch != '\\' {
            decoded.push(ch);
        } else if let Some(escaped) = chars.next() {
            let codepoint = match escaped {
                'u' if spark => take_digits(&mut chars, 4, 16),
                'U' if spark => take_digits(&mut chars, 8, 16),
                '0' | '1' if spark => take_digits(&mut chars, 2, 8)
                    .map(|digits| (u32::from(escaped) - u32::from('0')) * 64 + digits),
                _ => None,
            };
            if let Some(codepoint) = codepoint {
                let scalar = char::from_u32(codepoint).ok_or_else(|| {
                    plan_datafusion_err!("Invalid Unicode scalar in Spark string literal")
                })?;
                decoded.push(scalar);
                continue;
            }
            if matches!(escaped, '%' | '_') {
                decoded.push('\\');
            }
            decoded.push(match escaped {
                '0' => '\0',
                'b' => '\u{8}',
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                'Z' => '\u{1a}',
                other => other,
            });
        }
    }
    Ok(decoded)
}

fn take_digits(chars: &mut Chars<'_>, count: usize, radix: u32) -> Option<u32> {
    let mut tail = chars.clone();
    let value = (0..count).try_fold(0, |value, _| {
        Some(value * radix + tail.next()?.to_digit(radix)?)
    })?;
    *chars = tail;
    Some(value)
}
